"""Backbone router: MLP / Self-Attn / HeteroGNN.

Unified forward contract:
    model(item_embs, llm_feats=None, user_emb=None, genre_M=None) -> [N]
"""

import torch
from .gnn_model import MLPModel, SelfAttnModel, HeteroGNN


class Reranker:
    def __init__(
        self,
        item_dim: int,
        user_dim: int,
        num_genres: int,
        llm_feat_dim: int = 10,
        top_k: int = 10,
        hidden_dim: int = 128,
        num_layers: int = 2,
        lr: float = 1e-3,
        dropout: float = 0.1,
        weight_decay: float = 1e-4,
        model_type: str = "gnn",
        num_heads: int = 4,
        device=None,
        **legacy_kwargs,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.top_k = top_k
        self.model_type = model_type.lower()
        self.item_dim = item_dim
        self.user_dim = user_dim
        self.num_genres = num_genres
        self.llm_feat_dim = llm_feat_dim

        if self.model_type == "mlp":
            self.model = MLPModel(
                in_dim=item_dim + llm_feat_dim,
                hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
            ).to(self.device)
        elif self.model_type == "selfattn":
            self.model = SelfAttnModel(
                in_dim=item_dim + llm_feat_dim,
                hidden_dim=hidden_dim, num_layers=num_layers,
                num_heads=num_heads, dropout=dropout,
            ).to(self.device)
        elif self.model_type == "gnn":
            self.model = HeteroGNN(
                item_dim=item_dim, user_dim=user_dim,
                num_genres=num_genres, llm_feat_dim=llm_feat_dim,
                hidden_dim=hidden_dim, num_layers=num_layers,
                num_heads=num_heads, dropout=dropout,
            ).to(self.device)
        else:
            raise ValueError(f"Unknown model_type={model_type}")

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

    @torch.no_grad()
    def score(self, item_embs, llm_feats=None, user_emb=None, genre_M=None):
        self.model.eval()
        return self.model(item_embs, llm_feats, user_emb, genre_M)