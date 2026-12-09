import torch
from torch import nn
import torch.nn.functional as F

from audiocodec.models.neural.decoder import Decoder
from audiocodec.models.neural.encoder import Encoder
from audiocodec.models.neural.quantizer import ResidualVectorQuantizer


class NeuralAudioCodec(nn.Module):
    """Encoder -> (optional down-projection) -> RVQ -> (optional up-projection)
    -> decoder.

    vq_dim=None keeps the original layout: the quantizer works directly on
    the encoder's layer-normalized latent. With vq_dim set, 1x1 convs map
    latent_dim -> vq_dim before the quantizer and vq_dim -> latent_dim after
    it, and the layer norm moves to the vq_dim space.
    """

    def __init__(
        self,
        channels=(64, 128, 256, 256),
        latent_dim=256,
        num_quantizers=2,
        codebook_size=128,
        vq_dim=None,
        encoder_norm=True
    ):
        super().__init__()

        self.vq_dim = int(vq_dim) if vq_dim else None
        use_projection = self.vq_dim is not None

        self.encoder = Encoder(
            channels, latent_dim,
            normalize=encoder_norm and not use_projection
        )

        if use_projection:
            self.pre_vq = nn.Conv1d(latent_dim, self.vq_dim, kernel_size=1)
            self.post_vq = nn.Conv1d(self.vq_dim, latent_dim, kernel_size=1)
        else:
            self.pre_vq = None
            self.post_vq = None

        self.quantizer = ResidualVectorQuantizer(
            self.vq_dim if use_projection else latent_dim,
            num_quantizers,
            codebook_size
        )

        self.decoder = Decoder(channels, latent_dim)

    def encode_latent(self, audio):
        """Audio -> latent in the quantizer's space, [B, vq_dim or D, T]."""

        z = self.encoder(audio)

        if self.pre_vq is not None:
            z = self.pre_vq(z)
            z = F.layer_norm(z.transpose(1, 2), (z.shape[1],)).transpose(1, 2)

        return z

    def decode_latent(self, q):
        """Latent in the quantizer's space -> waveform [B, 1, samples]."""

        if self.post_vq is not None:
            q = self.post_vq(q)

        return self.decoder(q)

    def forward(self, audio, quantize=True):
        z = self.encode_latent(audio)

        if quantize:
            q, indices, cb, commitment = self.quantizer(z)
        else:
            # Warmup / bypass mode: decoder sees the raw encoder latent
            # (through the same projections as the quantized path).
            q = z
            indices = None
            cb = z.new_tensor(0.0)
            commitment = z.new_tensor(0.0)

        rec = self.decode_latent(q)[..., :audio.shape[-1]]

        return rec, indices, cb, commitment

    @torch.no_grad()
    def encode_indices(self, audio):
        z = self.encode_latent(audio)

        _, indices, _, _ = self.quantizer(z)

        return indices
