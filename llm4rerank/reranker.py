"""LLM feature encoding + GNN reranking with 10-dim llm_feature."""

import ast
import torch
import torch.nn.functional as F

from .llm_encoder import LLMEncoder
from .gnn_reranker import Reranker
from .diversity import soft_genre_diversity, soft_embedding_diversity, genre_concentration_reg


class Reranking:

    def __init__(
        self,
        dataset_name,
        llm,
        user_fea=None,
        his_item_fea=None,
        item_fea=None,
        top_k=10,
        history_max=20,
        gnn_hidden=128,
        gnn_layers=2,
        gnn_lr=1e-3,
        llm_feat_dim=10,
        lambda_div=0.0,
        lambda_mmr=1.0,
        diversity_temperature=0.2,
        diversity_type="genre",
        label_mode="graded",
        loss_type="listnet",
        listnet_temperature=1.0,
        model_type="gnn",
        attn_heads=4,
        dropout=0.1,
        weight_decay=1e-4,
        device=None,
        **legacy_kwargs,
    ):
        self.dataset_name = dataset_name.lower()
        self.llm = llm
        self.top_k = top_k
        self.history_max = history_max

        self.gnn_hidden = gnn_hidden
        self.gnn_layers = gnn_layers
        self.gnn_lr = gnn_lr
        self.llm_feat_dim = llm_feat_dim
        self.lambda_div = lambda_div
        self.lambda_mmr = lambda_mmr
        self.diversity_temperature = diversity_temperature
        self.diversity_type = diversity_type
        self.label_mode = label_mode
        self.loss_type = loss_type
        self.listnet_temperature = listnet_temperature
        self.model_type = model_type.lower()
        self.attn_heads = attn_heads
        self.dropout = dropout
        self.weight_decay = weight_decay

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = LLMEncoder(
            llm_client=llm,
            user_features=user_fea or [],
            history_features=his_item_fea or [],
            item_features=item_fea or [],
            dataset_name=dataset_name,
            history_max=history_max,
        )

        self.reranker = None
        self._gnn_trained = False

        self.data = None
        self.candidate_id = []
        self.relevance_raw = None
        self.item_embs = None
        self.user_emb = None
        self.history_embs = None
        self.genre_to_idx = None
        self._pending_cached_emb = None

    def update_data(self, data, cached_emb=None):
        required = {"user_info", "history_items", "candidate_items"}
        missing = required - set(data)
        if missing:
            raise ValueError(f"Input data missing keys: {sorted(missing)}")
        candidates = data["candidate_items"]
        history = data["history_items"]
        if hasattr(candidates, "to_dict"):
            candidates = candidates.to_dict("records")
        if hasattr(history, "to_dict"):
            history = history.to_dict("records")
        ids = [x["item_id"] for x in candidates]
        self.data = {
            "user_info": data["user_info"],
            "history_items": history,
            "candidate_items": candidates,
        }
        self.candidate_id = ids
        self._pending_cached_emb = cached_emb

    def _encode_sample(self):
        cached = self._pending_cached_emb
        if cached is not None:
            cached_ids = cached.get("candidate_ids")
            if cached_ids is not None and list(cached_ids) != list(self.candidate_id):
                cached = None
                self._pending_cached_emb = None

        if cached is not None:
            dev = self.device
            user_emb = (cached["user_emb"].to(dev, dtype=torch.float32)
                        if cached["user_emb"] is not None else None)
            item_embs = cached["item_embs"].to(dev, dtype=torch.float32)
            relevance = cached["relevance"].to(dev, dtype=torch.float32)
            history_embs = (cached["history_embs"].to(dev, dtype=torch.float32)
                            if cached["history_embs"] is not None else None)
        else:
            out = self.encoder.encode_sample(
                self.data["user_info"],
                self.data["history_items"],
                self.data["candidate_items"],
            )
            if isinstance(out, (tuple, list)) and len(out) == 4:
                user_emb, item_embs, relevance, history_embs = out
            else:
                user_emb, item_embs, relevance = out
                history_embs = None

        self.user_emb = user_emb
        self.item_embs = item_embs
        self.relevance_raw = relevance.float()
        self.history_embs = history_embs

        if self.reranker is None:
            if self.genre_to_idx is None:
                self._build_genre_vocab([self.data])
            num_genres = len(self.genre_to_idx)

            item_dim = item_embs.size(1)
            user_dim = user_emb.size(0) if user_emb is not None else 1

            print(
                f"[dim] item_emb={item_dim} user_emb={user_dim} "
                f"num_genres={num_genres} llm_feat_dim={self.llm_feat_dim}",
                flush=True,
            )

            self.reranker = Reranker(
                item_dim=item_dim,
                user_dim=user_dim,
                num_genres=num_genres,
                llm_feat_dim=self.llm_feat_dim,
                top_k=self.top_k,
                hidden_dim=self.gnn_hidden,
                num_layers=self.gnn_layers,
                lr=self.gnn_lr,
                dropout=self.dropout,
                weight_decay=self.weight_decay,
                model_type=self.model_type,
                num_heads=self.attn_heads,
                device=self.device,
            )

    def _preselect(self):
        return torch.arange(len(self.candidate_id))

    def _build_llm_feat(self, idx):
        """Return [N, 10] llm_feature, guaranteed to be NaN-free."""
        # ★ 如果设置为 0，则直接返回 None（完全不用 LLM 特征）
        if self.llm_feat_dim == 0:
            return None
            
        raw = self.relevance_raw[idx].to(self.device)
        item_embs = self.item_embs[idx].to(self.device)
        # ... 后面的代码保持不变 ...
        N = raw.numel()
        device = self.device

        # ===== 0~3: item-level =====
        if N > 1:
            rank = torch.argsort(torch.argsort(raw, descending=True)).float()
            rank_pct = 1.0 - rank / (N - 1)
            std = raw.std().clamp(min=1e-6)
        else:
            rank_pct = torch.zeros_like(raw)
            std = torch.ones((), device=device)  # 避免除以 0 导致 NaN

        mean = raw.mean()
        raw_z = ((raw - mean) / std).clamp(-3.0, 3.0)

        gap_to_top1 = (raw.max() - raw).clamp(min=0.0)
        if N > 1:
            gap_std = gap_to_top1.std()
            if gap_std > 1e-6:
                gap_to_top1 = gap_to_top1 / gap_std
            else:
                gap_to_top1 = torch.zeros_like(gap_to_top1)
        else:
            gap_to_top1 = torch.zeros_like(gap_to_top1)

        k_eff = min(self.top_k, N) if N > 0 else 1
        if N > 0:
            threshold = raw.topk(k_eff).values[-1]
            in_topk = (raw >= threshold).float()
        else:
            in_topk = torch.zeros_like(raw)

        # ===== 4~6: candidate-level =====
        log_N_val = torch.log(torch.tensor(float(max(N, 1)), device=device))
        log_N = log_N_val.expand(N)

        if N > 1:
            p = torch.softmax(raw, dim=0)
            entropy = -(p * (p + 1e-8).log()).sum()
            norm = torch.log(torch.tensor(float(N), device=device)).clamp(min=1e-6)
            entropy = (entropy / norm).expand(N)
        else:
            entropy = torch.zeros(N, device=device)

        if N > 1:
            top2 = raw.topk(2).values
            top1_gap = (top2[0] - top2[1]) / std.clamp(min=1e-6)
            top1_gap = top1_gap.clamp(0.0, 5.0).expand(N)
        else:
            top1_gap = torch.zeros(N, device=device)

        # ===== 7~9: interaction =====
        if N > 0:
            i_n = F.normalize(item_embs, dim=-1)
        else:
            i_n = item_embs

        if self.user_emb is not None and self.user_emb.numel() == item_embs.size(-1):
            u_n = F.normalize(self.user_emb.to(device).view(1, -1), dim=-1)
            cos_ui = (i_n @ u_n.t()).squeeze(-1)
        else:
            cos_ui = torch.zeros(N, device=device)

        H = self.history_embs
        if H is not None and H.numel() > 0 and H.size(-1) == item_embs.size(-1):
            h_n = F.normalize(H.to(device), dim=-1)
            sim_hi = i_n @ h_n.t()
            cos_hi_max = sim_hi.max(-1).values
            cos_hi_mean = sim_hi.mean(-1)
        else:
            cos_hi_max = torch.zeros(N, device=device)
            cos_hi_mean = torch.zeros(N, device=device)

        feat = torch.stack(
            [rank_pct, raw_z, gap_to_top1, in_topk,
             log_N, entropy, top1_gap,
             cos_ui, cos_hi_max, cos_hi_mean],
            dim=-1,
        )
        
        # ★ 核心截断逻辑：根据传入的 llm_feat_dim 取前 N 维
        feat = feat[:, :self.llm_feat_dim]
        
        # 彻底杜绝 NaN 流入模型
        return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    

    def _build_inputs(self, idx):
        item_embs = self.item_embs[idx].to(self.device)
        llm_feats = self._build_llm_feat(idx)
        genre_M = self._genre_matrix(idx).to(self.device)
        return item_embs, llm_feats, genre_M

    def _labels_for(self, idx):
        labels = []
        for i in idx:
            item = self.data["candidate_items"][i]
            value = item.get("score")
            
            # 如果没有 score，计算点击 (KuaiRand)
            if value is None:
                value = float(item.get("is_click", 0)) + float(item.get("is_like", 0))
                
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = 0.0
                
            if self.label_mode == "graded":
                if "kuairand" in self.dataset_name.lower():
                    labels.append(max(0.0, min(1.0, value / 2.0)))
                elif "anime" in self.dataset_name.lower():
                    # Anime 数据：1.0 是正样本，0.0 是负样本
                    labels.append(1.0 if value > 0 else 0.0)
                else:
                    # ML-1M 数据
                    labels.append(max(0.0, min(1.0, (value - 1.0) / 4.0)))
            else:
                thresh = 1.0 if "kuairand" in self.dataset_name.lower() else 4.0
                if "anime" in self.dataset_name.lower():
                    thresh = 1.0
                labels.append(1.0 if value >= thresh else 0.0)
                
        return torch.tensor(labels, dtype=torch.float32, device=self.device)

    @staticmethod
    def _parse_genre_tokens(g):
        if g is None:
            return []
        if isinstance(g, (list, tuple)):
            return [str(x).strip() for x in g if str(x).strip()]
        s = str(g).strip()
        if not s:
            return []
        if s.startswith("[") and s.endswith("]"):
            try:
                val = ast.literal_eval(s)
                if isinstance(val, (list, tuple)):
                    return [str(x).strip() for x in val if str(x).strip()]
            except (ValueError, SyntaxError):
                pass
        if "|" in s:
            return [t.strip() for t in s.split("|") if t.strip()]
        return [s]

    def _build_genre_vocab(self, data_list, min_freq=10, max_genres=25):
        from collections import Counter
        counter = Counter()
        for data in data_list:
            for item in data.get("candidate_items", []):
                raw_field = item.get("genre", item.get("tag", ""))
                for token in self._parse_genre_tokens(raw_field):
                    counter[token] += 1
        kept = [g for g, _ in counter.most_common(max_genres) if counter[g] >= min_freq]
        self.genre_to_idx = {g: i for i, g in enumerate(kept)}
        self.genre_to_idx["__other__"] = len(kept)
        top = [f"{g}({counter[g]})" for g in kept[:8]]
        print(
            f"[vocab] genre/tag vocab built, |G| = {len(self.genre_to_idx)}, "
            f"kept {len(kept)} from {len(counter)} raw tokens",
            flush=True,
        )
        print(f"[vocab] top: {top}", flush=True)

    def _genre_matrix(self, idx):
        if self.genre_to_idx is None:
            self._build_genre_vocab([self.data])
        G = len(self.genre_to_idx)
        M = torch.zeros(len(idx), G, device=self.device)
        other_idx = self.genre_to_idx["__other__"]
        for r, i in enumerate(idx):
            item = self.data["candidate_items"][i]
            raw_field = item.get("genre", item.get("tag", ""))
            tokens = self._parse_genre_tokens(raw_field)
            matched = False
            for t in tokens:
                if t in self.genre_to_idx and t != "__other__":
                    M[r, self.genre_to_idx[t]] = 1.0
                    matched = True
            if not matched:
                M[r, other_idx] = 1.0
        return M

    def _listnet_loss(self, scores, labels):
        T = max(self.listnet_temperature, 1e-6)
        q = labels / labels.sum().clamp(min=1e-6)
        return -(q * F.log_softmax(scores / T, dim=0)).sum()

    def _compute_diversity(self, scores, genre_M, embeddings):
        if self.diversity_type == "genre":
            return soft_genre_diversity(
                scores, genre_M,
                temperature=self.diversity_temperature, k=self.top_k)
        return soft_embedding_diversity(
            scores, embeddings,
            temperature=self.diversity_temperature, k=self.top_k)

    @staticmethod
    def _mmr_select(scores, genre_M, k, lambda_mmr=0.7):
        N = scores.numel()
        k = min(k, N)
        s_list = scores.detach().cpu().tolist()
        G = genre_M.cpu()
        inter = (G @ G.t()).clamp(min=0.0)
        sizes = G.sum(-1, keepdim=True)
        union = sizes + sizes.t() - inter
        jac = (inter / union.clamp(min=1e-6)).tolist()
        selected, remaining = [], set(range(N))
        while len(selected) < k and remaining:
            if not selected:
                best = max(remaining, key=lambda i: s_list[i])
            else:
                best, best_v = None, -1e18
                for i in remaining:
                    max_sim = max(jac[i][j] for j in selected)
                    v = lambda_mmr * s_list[i] - (1.0 - lambda_mmr) * max_sim
                    if v > best_v:
                        best_v, best = v, i
            selected.append(best)
            remaining.remove(best)
        return selected

    def fit(self, train_data, epochs=5, log_every=1, on_epoch_end=None,
            cached_embs=None):
        n = len(train_data)
        if n == 0:
            raise ValueError("Training data is empty.")
        if self.genre_to_idx is None:
            self._build_genre_vocab(train_data)

        for epoch in range(epochs):
            warmup_epochs = max(1, int(epochs * 0.5))
            div_scale = min(1.0, (epoch + 1) / warmup_epochs)

            tot_loss = tot_div = tot_corr = tot_div_reg = 0.0
            pos = cnt = ok = 0

            for i, sample in enumerate(train_data):
                try:
                    c = cached_embs[i] if cached_embs is not None else None
                    self.update_data(sample, cached_emb=c)
                    self._encode_sample()

                    idx = self._preselect()
                    item_embs, llm_feats, genre_M = self._build_inputs(idx)
                    user_emb_dev = (
                        self.user_emb.to(self.device)
                        if self.user_emb is not None else None)

                    labels = self._labels_for(idx)
                    thresh = 0.5 if "kuairand" in self.dataset_name.lower() else 0.75
                    labels_bin = (labels >= thresh).float()
                    pos += int(labels_bin.sum().item())
                    cnt += labels_bin.numel()

                    self.reranker.model.train()
                    s = self.reranker.model(
                        item_embs, llm_feats, user_emb_dev, genre_M)
                    loss_rank = self._listnet_loss(s, labels)

                    if self.lambda_div > 0.0:
                        div_reg = genre_concentration_reg(
                            s, genre_M, k=self.top_k,
                            temperature=self.diversity_temperature)
                        loss = loss_rank + (self.lambda_div * div_scale) * div_reg
                    else:
                        with torch.no_grad():
                            div_reg = genre_concentration_reg(
                                s, genre_M, k=self.top_k,
                                temperature=self.diversity_temperature)
                        loss = loss_rank

                    if torch.isnan(loss) or torch.isinf(loss):
                        continue # 防御性拦截

                    self.reranker.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.reranker.model.parameters(), 5.0)
                    self.reranker.optimizer.step()

                    with torch.no_grad():
                        s_det = s.detach()
                        if labels.numel() > 1 and s_det.numel() > 1 and labels.std() > 1e-6 and s_det.std() > 1e-6:
                            corr = torch.corrcoef(torch.stack([labels, s_det]))[0, 1].item()
                        else:
                            corr = 0.0
                        div = self._compute_diversity(s, genre_M, item_embs)

                    tot_loss += loss.item()
                    tot_div += div.item()
                    tot_corr += corr
                    tot_div_reg += div_reg.item()
                    ok += 1

                except Exception as exc:
                    print(f"[fit] sample {i} skipped: {exc}", flush=True)

            if ok == 0:
                raise RuntimeError("No training samples succeeded.")

            if (epoch + 1) % log_every == 0:
                print(
                    f"[fit] epoch {epoch+1}/{epochs} "
                    f"loss={tot_loss/ok:.4f} corr={tot_corr/ok:.4f} "
                    f"div={tot_div/ok:.4f} div_reg={tot_div_reg/ok:.4f} "
                    f"pos_ratio={pos/max(cnt,1):.4f} ok={ok}/{n}",
                    flush=True,
                )

            if on_epoch_end is not None:
                self._gnn_trained = True
                on_epoch_end(epoch + 1, self)

        self._gnn_trained = True

    @torch.no_grad()
    def rerank(self, data, cached_emb=None):
        self.update_data(data, cached_emb=cached_emb)
        self._encode_sample()
        idx = self._preselect()

        item_embs, llm_feats, genre_M = self._build_inputs(idx)
        user_emb_dev = (
            self.user_emb.to(self.device)
            if self.user_emb is not None else None)

        if self._gnn_trained:
            s = self.reranker.score(
                item_embs, llm_feats, user_emb_dev, genre_M)
            final_scores = torch.sigmoid(s).cpu()
        else:
            final_scores = self.relevance_raw[idx].cpu()

        N = len(idx)
        order = final_scores.argsort(descending=True).tolist()

        if self.lambda_mmr < 1.0 and self.top_k > 1 and self.top_k <= N:
            mmr_idx = self._mmr_select(
                final_scores, genre_M.cpu(),
                k=self.top_k, lambda_mmr=self.lambda_mmr)
            mmr_set = set(mmr_idx)
            rest_idx = [i for i in order if i not in mmr_set]
            final_order = list(mmr_idx) + rest_idx
        else:
            final_order = order

        ranked_ids = [self.candidate_id[idx[i]] for i in final_order]
        final_ids = ranked_ids[: self.top_k]

        full_scores = [float("-inf")] * len(self.candidate_id)
        for i in range(N):
            full_scores[idx[i]] = float(final_scores[i].item())

        return final_ids, [["gnn_rank", "gnn_rank"], [ranked_ids, ranked_ids]], full_scores