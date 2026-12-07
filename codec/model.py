
import torch
from torch import nn
import torch.nn.functional as F


class ResidualVectorQuantizer(nn.Module):
    """Residual vector quantizer with straight-through gradients."""

    def __init__(self, dim, stages=2, codebook_size=128):
        super().__init__()

        self.stages = stages
        self.codebook_size = codebook_size

        self.codebooks = nn.ModuleList([
            nn.Embedding(codebook_size, dim)
            for _ in range(stages)
        ])

        for emb in self.codebooks:
            nn.init.uniform_(
                emb.weight,
                -1.0 / codebook_size,
                1.0 / codebook_size
            )

    @staticmethod
    def _nearest_indices(vectors, centers):
        distances = (
            vectors.pow(2).sum(dim=1, keepdim=True)
            - 2 * vectors @ centers.t()
            + centers.pow(2).sum(dim=1)
        )

        return distances.argmin(dim=1)

    @staticmethod
    @torch.no_grad()
    def _kmeans(data, num_clusters, iterations=25):
        """
        Run Lloyd's k-means algorithm on latent vectors.
        """

        num_vectors = data.shape[0]

        if num_vectors < num_clusters:
            raise ValueError(
                f"K-means needs at least {num_clusters} vectors, "
                f"but received {num_vectors}."
            )

        # Initialize centers from distinct data vectors.
        selected = torch.randperm(
            num_vectors,
            device=data.device
        )[:num_clusters]

        centers = data[selected].clone()

        for _ in range(iterations):
            labels = ResidualVectorQuantizer._nearest_indices(
                data,
                centers
            )

            sums = torch.zeros_like(centers)
            sums.index_add_(0, labels, data)

            counts = torch.bincount(
                labels,
                minlength=num_clusters
            )

            nonempty = counts > 0

            new_centers = centers.clone()
            new_centers[nonempty] = (
                sums[nonempty]
                / counts[nonempty].unsqueeze(1)
            )

            # Replace empty clusters with random data vectors.
            empty = ~nonempty

            if empty.any():
                replacement_indices = torch.randint(
                    num_vectors,
                    (int(empty.sum().item()),),
                    device=data.device
                )

                new_centers[empty] = data[replacement_indices]

            centers = new_centers

        return centers

    @torch.no_grad()
    def initialize_codebooks(
        self,
        latent_batches,
        kmeans_iterations=25,
        max_samples=50000
    ):
        """
        Initialize codebooks using real encoder latent vectors.

        latent_batches:
            Iterable of encoder outputs with shape [B, D, T].

        Each codebook is initialized from the residual left by
        the previous codebook.
        """

        vectors = []

        for z in latent_batches:
            if z.ndim != 3 or z.shape[1] != self.codebooks[0].embedding_dim:
                raise ValueError(
                    "Expected encoder outputs with shape [B, D, T]."
                )

            flattened = z.transpose(1, 2).reshape(
                -1,
                z.shape[1]
            )

            vectors.append(flattened)

        if not vectors:
            raise ValueError("No latent vectors were provided.")

        device = self.codebooks[0].weight.device
        dtype = self.codebooks[0].weight.dtype

        data = torch.cat(vectors, dim=0).to(
            device=device,
            dtype=dtype
        )

        if not torch.isfinite(data).all():
            raise ValueError("Latent vectors contain NaN or infinity.")

        # Limit the number of vectors used for initialization.
        if data.shape[0] > max_samples:
            selected = torch.randperm(
                data.shape[0],
                device=device
            )[:max_samples]

            data = data[selected]

        if data.shape[0] < self.codebook_size:
            raise ValueError(
                "Not enough latent vectors to initialize the codebook. "
                f"Need at least {self.codebook_size}, "
                f"received {data.shape[0]}."
            )

        residual = data

        for stage, embedding in enumerate(self.codebooks):
            centers = self._kmeans(
                residual,
                self.codebook_size,
                iterations=kmeans_iterations
            )

            embedding.weight.copy_(centers)

            # Quantize the residual using the newly initialized centers.
            indices = self._nearest_indices(residual, centers)

            quantized = centers[indices]

            # The next codebook learns what this one could not represent.
            residual = residual - quantized

            print(
                f"Initialized codebook {stage + 1}/{self.stages} "
                f"| residual RMS: "
                f"{residual.square().mean().sqrt().item():.6f}"
            )

    def forward(self, z):
        residual = z.transpose(1, 2)

        q_sum = torch.zeros_like(residual)
        indices_all = []

        cb_loss = z.new_tensor(0.0)
        commitment = z.new_tensor(0.0)

        for emb in self.codebooks:
            flat = residual.reshape(-1, residual.shape[-1])
            w = emb.weight

            indices = self._nearest_indices(flat, w)

            q = emb(indices).view_as(residual)

            cb_loss = cb_loss + F.mse_loss(
                q,
                residual.detach()
            )

            commitment = commitment + F.mse_loss(
                residual,
                q.detach()
            )

            q_st = residual + (q - residual).detach()

            q_sum = q_sum + q_st
            indices_all.append(
                indices.view(
                    residual.shape[0],
                    residual.shape[1]
                )
            )

            residual = residual - q.detach()

        return (
            q_sum.transpose(1, 2),
            torch.stack(indices_all, dim=1),
            cb_loss / self.stages,
            commitment / self.stages
        )

    def decode_indices(self, indices):
        total = None

        for stage, emb in enumerate(self.codebooks):
            q = emb(indices[:, stage])
            total = q if total is None else total + q

        return total.transpose(1, 2)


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
        return self.net(x)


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
                nn.LeakyReLU(0.2)
            ]

        layers += [
            nn.Conv1d(32, 1, kernel_size=7, padding=3),
            nn.Tanh()
        ]

        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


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

    def forward(self, audio):
        z = self.encoder(audio)

        q, indices, cb, commitment = self.quantizer(z)

        rec = self.decoder(q)[..., :audio.shape[-1]]

        return rec, indices, cb, commitment

    @torch.no_grad()
    def encode_indices(self, audio):
        z = self.encoder(audio)

        _, indices, _, _ = self.quantizer(z)

        return indices
