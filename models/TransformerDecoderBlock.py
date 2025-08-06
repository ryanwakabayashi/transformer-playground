import torch.nn as nn
from models.SingleHeadAttention import SingleHeadAttention
from models.MultiHeadAttention import MultiHeadAttention

class TransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, ff_dim, num_heads=8):
        super().__init__()
        # self.self_attn = SingleHeadAttention(d_model)
        # self.cross_attn = SingleHeadAttention(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, d_model)
        )

    def forward(self, x, enc_output, tgt_mask=None):
        # Masked self-attention
        x2 = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + x2)

        # Cross-attention
        x2 = self.cross_attn(x, enc_output, enc_output)
        x = self.norm2(x + x2)

        # Feedforward
        x2 = self.ff(x)
        x = self.norm3(x + x2)
        return x

    # def apply_masked_attention(self, attn_module, x, mask):
    #     attn_out = attn_module(x, x, x)
    #     if mask is not None:
    #         attn_out = attn_out.masked_fill(mask == 0, 0.0)
    #     return attn_out

    # def cross_attention(self, x, memory):
    #     # Manually run Q from x, K/V from encoder
    #     q = self.cross_attn.q_linear(x)
    #     k = self.cross_attn.k_linear(memory)
    #     v = self.cross_attn.v_linear(memory)
    #     attn = (q @ k.transpose(-2, -1)) * self.cross_attn.scale
    #     attn = attn.softmax(dim=-1)
    #     out = attn @ v
    #     return self.cross_attn.out_linear(out)
