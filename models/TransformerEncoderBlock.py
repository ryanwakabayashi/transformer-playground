import torch.nn as nn

from models.SingleHeadAttention import SingleHeadAttention
from models.MultiHeadAttention import MultiHeadAttention


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, ff_dim, num_heads=8):
        super().__init__()
        # self.attn = SingleHeadAttention(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.attn(x, x, x))
        x = self.norm2(x + self.ff(x))
        return x
