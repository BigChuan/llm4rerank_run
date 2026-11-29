import torch
import torch.nn as nn


# class LogOddsFusion(nn.Module):
#     """Learnable log-odds fusion of LLM prior and MLP reranker (Theorem 1).

#     s_i = (1 - w) * logit(p_llm_i) + w * mlp_logit_i + b,  w = sigmoid(alpha)
#     """

#     def __init__(self, init_mlp_weight: float = 0.5, init_bias: float = 0.0):
#         super().__init__()
#         p = torch.tensor(float(init_mlp_weight)).clamp(1e-4, 1 - 1e-4)
#         self.alpha = nn.Parameter(torch.log(p / (1 - p)))   # logit(init_w)
#         self.beta = nn.Parameter(torch.tensor(float(init_bias)))

#     @property
#     def mlp_weight(self) -> torch.Tensor:
#         return torch.sigmoid(self.alpha)

#     def forward(self, llm_prob: torch.Tensor, mlp_logit: torch.Tensor) -> torch.Tensor:
#         eps = 1e-6
#         p = llm_prob.clamp(eps, 1 - eps)
#         llm_logit = torch.log(p / (1 - p))
#         w = self.mlp_weight
#         return (1 - w) * llm_logit + w * mlp_logit + self.beta


class FixedLogOddsFusion(nn.Module):
    """固定权重的 Log-Odds 融合，带尺度标准化。
    
    公式: s_i = (1 - w) * norm(logit(p_llm)) + w * norm(mlp_logit)
    """
    def __init__(self, mlp_weight=0.5):
        super().__init__()
        self.w = float(mlp_weight)

    def forward(self, llm_prob: torch.Tensor, mlp_logit: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        p = llm_prob.clamp(eps, 1 - eps)
        llm_logit = torch.log(p / (1 - p))

        # 逐样本维度标准化，消除两个模型的幅度差异
        llm_std = llm_logit.std().clamp(min=1e-3)
        mlp_std = mlp_logit.std().clamp(min=1e-3)
        
        llm_norm = (llm_logit - llm_logit.mean()) / llm_std
        mlp_norm = (mlp_logit - mlp_logit.mean()) / mlp_std

        # 固定权重融合
        return (1 - self.w) * llm_norm + self.w * mlp_norm