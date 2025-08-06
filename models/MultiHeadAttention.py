import torch.nn as nn
import torch

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.scale = self.head_dim ** -0.5

    def forward(self, q, k, v, mask=None):
        # B, T, _ = q.size()
        #
        # # Linear projections
        # q = self.q_linear(q).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # k = self.k_linear(k).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # v = self.v_linear(v).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        B, T_q, _ = q.shape
        B, T_k, _ = k.shape
        B, T_v, _ = v.shape

        # Linear projections
        q = self.q_linear(q).view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T_q, D]
        k = self.k_linear(k).view(B, T_k, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T_k, D]
        v = self.v_linear(v).view(B, T_v, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T_v, D]

        # Attention
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, T_q, -1)
        return self.out_proj(out)
