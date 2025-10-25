from torch import nn
import torch

class AudioCaptionTransformer(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, spectrogram, caption_ids):
        memory = self.encoder(spectrogram)
        target_input = caption_ids[:, :-1]
        return self.decoder(target=target_input, memory=memory)

