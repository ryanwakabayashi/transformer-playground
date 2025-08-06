import torch.nn as nn
import torch
from models.TransformerEncoderBlock import TransformerEncoderBlock

class SimpleEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, ff_dim, pad_token_id, num_heads=8, max_len=64):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))
        self.encoder = TransformerEncoderBlock(d_model, ff_dim, num_heads)

    def forward(self, input_ids):
        x = self.embedding(input_ids) + self.pos_embedding[:, :input_ids.size(1), :]
        x = self.encoder(x)
        return x

    # def forward(self, input_ids):
    #     print("input_ids shape:", input_ids.shape)
    #     emb = self.embedding(input_ids)
    #     print("embedding shape:", emb.shape)
    #     pos = self.pos_embedding[:, :input_ids.size(1), :]
    #     print("pos_embedding slice shape:", pos.shape)
    #     x = emb + pos
    #     x = self.encoder(x)
    #     return x