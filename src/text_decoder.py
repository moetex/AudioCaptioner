import torch
from torch import nn


class TextDecoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, max_seq_len=50):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, embed_dim))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )
        self.fc_out = nn.Linear(embed_dim, vocab_size)

    def forward(self, target, memory):
        embedded_target = self.embedding(target.long())
        sliced_pos_embed = self.pos_embed[:, :target.shape[1], :]

        target_embed = embedded_target + sliced_pos_embed
        target_mask = self.generate_square_subsequent_mask(target.shape[1]).to(target.device)

        output = self.transformer_decoder(
            tgt=target_embed,
            memory=memory,
            tgt_mask=target_mask
        )

        return self.fc_out(output)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        return mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
