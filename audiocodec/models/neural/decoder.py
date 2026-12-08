from torch import nn
 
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
        return self.activation(x + residual)
 
class Decoder(nn.Module):
    def __init__(self, channels=(64, 128, 256, 256), latent_dim=256):
        super().__init__()
 
        layers = [
            nn.Conv1d(latent_dim, channels[-1], kernel_size=3, padding=1),
            nn.LeakyReLU(0.2)
        ]
 
        rev = list(channels[::-1])
 
        for i, in_ch in enumerate(rev):
            out_ch = rev[i + 1] if i + 1 < len(rev) else 32

            layers += [
                nn.ConvTranspose1d(
                    in_ch,
                    out_ch,
                    kernel_size=8,
                    stride=2,
                    padding=3
                ),
                nn.LeakyReLU(0.2),
                ResidualBlock(
                    out_ch,
                    dilation=2 ** (len(rev) - 1 - i)
                )
            ]
 
        layers += [
            nn.Conv1d(32, 1, kernel_size=7, padding=3),
            nn.Tanh()
        ]
 
        self.net = nn.Sequential(*layers)
 
    def forward(self, z):
        return self.net(z)
 