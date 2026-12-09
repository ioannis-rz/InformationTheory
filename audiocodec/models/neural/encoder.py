from torch import nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.activation = nn.LeakyReLU(0.2)

    def forward(self, x):
        residual = self.activation(self.conv1(x))
        residual = self.conv2(residual)
        return x + residual

class Encoder(nn.Module):
    def __init__(self, channels=(64, 128, 256, 256), latent_dim=256,
                 normalize=True):
        """
        normalize: per-frame layer norm on the output. When the model uses a
                   projection before the quantizer, the norm is applied after
                   that projection instead (see NeuralAudioCodec), so this is
                   False there.
        """
        super().__init__()

        self.normalize = normalize

        layers = []
        in_ch = 1

        for i, out_ch in enumerate(channels):
            layers += [
                nn.Conv1d(
                    in_ch,
                    out_ch,
                    kernel_size=7,
                    stride=2,
                    padding=3
                ),
                nn.LeakyReLU(0.2),
                ResidualBlock(
                    out_ch,
                    dilation=2 ** i
                )
            ]

            in_ch = out_ch

        layers.append(
            nn.Conv1d(in_ch, latent_dim, kernel_size=3, padding=1)
        )

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        h = self.net(x)  # [B, D, T]

        if not self.normalize:
            return h

        # Per-frame normalization (no learnable scale) keeps the latent
        # RMS near 1 so it cannot drift away from the codebooks.
        h = F.layer_norm(h.transpose(1, 2), (h.shape[1],))
        return h.transpose(1, 2)
