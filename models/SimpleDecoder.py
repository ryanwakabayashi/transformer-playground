import torch
import torch.nn as nn
from models.TransformerDecoderBlock import TransformerDecoderBlock  # if separate file

class SimpleDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, ff_dim, pad_token_id, num_heads=8, max_len=64, num_layers=1):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(d_model, ff_dim, num_heads) for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    def generate_subsequent_mask(self, seq_len, device):
        # Causal mask: 1s in lower triangle, 0s above
        # return torch.tril(torch.ones(seq_len, self.d_model, device=device)).unsqueeze(0)
        return torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0)

    def forward(self, decoder_input_ids, encoder_output):
        batch_size, seq_len = decoder_input_ids.size()

        # Embed + position
        x = self.embedding(decoder_input_ids) + self.pos_embedding[:, :seq_len, :]

        # Generate mask: shape [1, seq_len, seq_len]
        tgt_mask = self.generate_subsequent_mask(seq_len, x.device)

        # Pass through decoder blocks
        for layer in self.layers:
            x = layer(x, encoder_output, tgt_mask)

        # Output logits
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]
        return logits
