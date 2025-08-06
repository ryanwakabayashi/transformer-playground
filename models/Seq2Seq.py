import torch.nn as nn

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, input_ids, decoder_input_ids):
        enc_out = self.encoder(input_ids)
        logits = self.decoder(decoder_input_ids, enc_out)
        return logits
