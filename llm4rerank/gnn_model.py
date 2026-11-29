"""User-Item-Genre Heterogeneous GNN with LLM side-feature fusion.

Same topology as the clean version (item + user + genre nodes, no
item-item edges, no user/genre shortcut), with one addition:

    item_proj input = concat(item_embs, llm_feats)

where ``llm_feats`` is a small [N, K] feature vector combining
item-level statistics, candidate-set statistics, and item-user /
item-history interactions. See reranker._build_llm_feat for details.

Explicit non-edges
------------------
No item ↔ item edges. No z_score residual on the logits. The llm_feats
is a *feature* (goes through Linear + GNN), not a shortcut.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #

class MLPModel(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        layers, last = [], in_dim
        for _ in range(num_layers):
            layers += [nn.Linear(last, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            last = hidden_dim
        layers += [nn.Linear(last, 1, bias=False)]
        self.net = nn.Sequential(*layers)

    def forward(self, item_embs, llm_feats=None, user_emb=None, genre_M=None):
        x = torch.cat([item_embs, llm_feats], -1) if llm_feats is not None else item_embs
        return self.net(x).squeeze(-1)


class SelfAttnModel(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout, batch_first=True,
            activation="gelu", norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, item_embs, llm_feats=None, user_emb=None, genre_M=None):
        x = torch.cat([item_embs, llm_feats], -1) if llm_feats is not None else item_embs
        h = self.input_proj(x).unsqueeze(0)
        h = self.encoder(h).squeeze(0)
        return self.head(self.norm(h)).squeeze(-1)


# --------------------------------------------------------------------------- #
# HeteroGNN (clean version + llm_feat fusion)
# --------------------------------------------------------------------------- #

class HeteroGNN(nn.Module):
    def __init__(
        self,
        item_dim: int,
        user_dim: int,
        num_genres: int,
        llm_feat_dim: int = 10,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,           # API compat, single head
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_genres = num_genres
        self.llm_feat_dim = llm_feat_dim

        # item projection now takes concat(item_embs, llm_feats)
        self.item_proj = nn.Sequential(
            nn.Linear(item_dim + llm_feat_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.user_proj = nn.Sequential(
            nn.Linear(user_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.genre_emb = nn.Embedding(num_genres, hidden_dim)
        nn.init.normal_(self.genre_emb.weight, std=1.0)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "item_ffn": nn.Sequential(
                    nn.Linear(hidden_dim * 3, hidden_dim * 2),
                    nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                ),
                "user_ffn": nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim * 2),
                    nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                ),
                "genre_ffn": nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim * 2),
                    nn.GELU(), nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                ),
                "norm_item": nn.LayerNorm(hidden_dim),
                "norm_user": nn.LayerNorm(hidden_dim),
                "norm_genre": nn.LayerNorm(hidden_dim),
            }))

        self.dropout = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        item_embs: torch.Tensor,           # [N, item_dim]
        llm_feats: torch.Tensor = None,    # [N, llm_feat_dim]
        user_emb: torch.Tensor = None,     # [user_dim]
        genre_M: torch.Tensor = None,      # [N, G]
        return_genre: bool = False,
    ):
        N = item_embs.size(0)
        device = item_embs.device

        # fuse item_embs + llm_feats
        if llm_feats is not None:
            item_input = torch.cat([item_embs, llm_feats], dim=-1)
        else:
            item_input = item_embs

        if N > 1:
            h_item = self.item_proj(item_input)                       # [N, H]
        else:
            h_item = self.item_proj[0](item_input)                    # skip BN

        if user_emb is not None:
            h_user = self.user_proj(user_emb.view(-1).unsqueeze(0))   # [1, H]
        else:
            h_user = torch.zeros(1, self.hidden_dim, device=device)

        h_genre = self.genre_emb.weight                               # [G, H]

        if genre_M is not None and genre_M.size(1) > 0:
            M = genre_M.float()
            M_i_norm = M / M.sum(1, keepdim=True).clamp(min=1.0)
            M_g_norm = M.t() / M.sum(0).unsqueeze(-1).clamp(min=1.0)
        else:
            M_i_norm = M_g_norm = None

        for layer in self.layers:
            # 1. genre -> item
            if M_i_norm is not None:
                h_genre_agg = M_i_norm @ h_genre
            else:
                h_genre_agg = torch.zeros(N, self.hidden_dim, device=device)

            # 2. item update
            h_user_bcast = h_user.expand(N, -1)
            item_in = torch.cat([h_item, h_user_bcast, h_genre_agg], -1)
            h_item = layer["norm_item"](h_item + layer["item_ffn"](item_in))

            # 3. item -> genre
            if M_g_norm is not None:
                h_item_agg = M_g_norm @ h_item
                genre_in = torch.cat([h_genre, h_item_agg], -1)
                h_genre = layer["norm_genre"](h_genre + layer["genre_ffn"](genre_in))

            # 4. item -> user
            h_item_mean = h_item.mean(0, keepdim=True)
            user_in = torch.cat([h_user, h_item_mean], -1)
            h_user = layer["norm_user"](h_user + layer["user_ffn"](user_in))

        logits = self.head(self.final_norm(h_item)).squeeze(-1)
        if return_genre:
            return logits, h_genre
        return logits