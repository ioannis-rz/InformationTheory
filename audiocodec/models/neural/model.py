import torch
from torch import nn

from audiocodec.models.neural.decoder import Decoder
from audiocodec.models.neural.encoder import Encoder
from audiocodec.models.neural.quantizer import ResidualVectorQuantizer


class NeuralAudioCodec(nn.Module):
    def __init__(
        self,
        channels=(64, 128, 256, 256),
        latent_dim=256,
        num_quantizers=2,
        codebook_size=128
    ):
        super().__init__()

        self.encoder = Encoder(channels, latent_dim)

        self.quantizer = ResidualVectorQuantizer(
            latent_dim,
            num_quantizers,
            codebook_size
        )

        self.decoder = Decoder(channels, latent_dim)

    def forward(self, audio, quantize=True):
        z = self.encoder(audio)

        if quantize:
            q, indices, cb, commitment = self.quantizer(z)
        else:
            # Warmup / bypass mode: decoder sees the raw encoder latent.
            q = z
            indices = None
            cb = z.new_tensor(0.0)
            commitment = z.new_tensor(0.0)

        rec = self.decoder(q)[..., :audio.shape[-1]]

        return rec, indices, cb, commitment

    @torch.no_grad()
    def encode_indices(self, audio):
        z = self.encoder(audio)

        _, indices, _, _ = self.quantizer(z)

        return indices