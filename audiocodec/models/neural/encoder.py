from torch import nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, channels=(64, 128, 256, 256), latent_dim=256):
        super().__init__()
 
        layers = []
        in_ch = 1
 
        for out_ch in channels:
            layers += [
                nn.Conv1d(
                    in_ch,
                    out_ch,
                    kernel_size=7,
                    stride=2,
                    padding=3
                ),
                nn.LeakyReLU(0.2)
            ]
 
            in_ch = out_ch
 
        layers.append(
            nn.Conv1d(in_ch, latent_dim, kernel_size=3, padding=1)
        )
 
        self.net = nn.Sequential(*layers)
 
    def forward(self, x):
        h = self.net(x)  # [B, D, T]
        return h
        # Per-frame normalization (no learnable scale) keeps the latent
        # RMS near 1 so it cannot drift away from the codebooks.
        # h = F.layer_norm(h.transpose(1, 2), (h.shape[1],))
 
        # return h.transpose(1, 2)
 