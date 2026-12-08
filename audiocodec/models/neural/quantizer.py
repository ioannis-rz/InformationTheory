import torch
from torch import nn
import torch.nn.functional as F


class ResidualVectorQuantizer(nn.Module):
    """Residual vector quantizer with EMA codebooks, dead-code reset and a
    single straight-through gradient."""

    def __init__(
        self,
        dim,
        stages=2,
        codebook_size=128,
        decay=0.99,
        eps=1e-5,
        dead_threshold=1.0,
        reset_every=50
    ):
        super().__init__()

        self.stages = stages
        self.codebook_size = codebook_size
        self.decay = decay
        self.eps = eps
        self.dead_threshold = dead_threshold
        self.reset_every = reset_every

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
            # Codebooks are updated by EMA, not by gradient descent.
            emb.weight.requires_grad_(False)

        self.register_buffer(
            "cluster_size",
            torch.ones(stages, codebook_size)
        )
        self.register_buffer(
            "embed_avg",
            torch.stack([e.weight.data.clone() for e in self.codebooks])
        )
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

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
        """Run Lloyd's k-means algorithm on latent vectors."""

        num_vectors = data.shape[0]

        if num_vectors < num_clusters:
            raise ValueError(
                f"K-means needs at least {num_clusters} vectors, "
                f"but received {num_vectors}."
            )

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

        latent_batches: iterable of encoder outputs with shape [B, D, T].
        Each codebook is initialized from the residual left by the
        previous codebook. The EMA state is reset to match the result,
        so the first EMA update does not overwrite the k-means centers.
        """

        vectors = []

        for z in latent_batches:
            if z.ndim != 3 or z.shape[1] != self.codebooks[0].embedding_dim:
                raise ValueError(
                    "Expected encoder outputs with shape [B, D, T]."
                )

            vectors.append(
                z.transpose(1, 2).reshape(-1, z.shape[1])
            )

        if not vectors:
            raise ValueError("No latent vectors were provided.")

        device = self.codebooks[0].weight.device
        dtype = self.codebooks[0].weight.dtype

        data = torch.cat(vectors, dim=0).to(device=device, dtype=dtype)

        if not torch.isfinite(data).all():
            raise ValueError("Latent vectors contain NaN or infinity.")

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

            # Reset EMA state so it starts from the k-means result.
            self.embed_avg[stage].copy_(centers)
            self.cluster_size[stage].fill_(1.0)

            indices = self._nearest_indices(residual, centers)
            quantized = centers[indices]
            residual = residual - quantized

            used = torch.bincount(
                indices,
                minlength=self.codebook_size
            ).gt(0).sum().item()

            print(
                f"Initialized codebook {stage + 1}/{self.stages} "
                f"| used entries: {used}/{self.codebook_size} "
                f"| residual RMS: "
                f"{residual.square().mean().sqrt().item():.6f}"
            )

    @torch.no_grad()
    def _ema_update(self, stage, flat, indices, allow_reset):
        K = self.codebook_size

        counts = torch.bincount(indices, minlength=K).to(flat.dtype)

        sums = torch.zeros(
            K,
            flat.shape[1],
            device=flat.device,
            dtype=flat.dtype
        )
        sums.index_add_(0, indices, flat)

        cs = self.cluster_size[stage]
        ea = self.embed_avg[stage]

        cs.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        ea.mul_(self.decay).add_(sums, alpha=1 - self.decay)

        n = cs.sum()
        smoothed = (cs + self.eps) / (n + K * self.eps) * n

        weight = self.codebooks[stage].weight
        weight.copy_(ea / smoothed.unsqueeze(1))

        if allow_reset:
            dead = cs < self.dead_threshold

            if dead.any():
                pick = torch.randint(
                    flat.shape[0],
                    (int(dead.sum().item()),),
                    device=flat.device
                )

                weight[dead] = flat[pick]
                ea[dead] = flat[pick]
                cs[dead] = 1.0

    def forward(self, z):
        z_t = z.transpose(1, 2)  # [B, T, D]

        residual = z_t
        q_sum = torch.zeros_like(z_t)
        indices_all = []
        commitment = z.new_tensor(0.0)

        # Store assignments and residuals for EMA updates after quantization.
        ema_data = []

        allow_reset = (
            self.training
            and int(self.step.item()) % self.reset_every == 0
        )

        for stage, emb in enumerate(self.codebooks):
            flat = residual.reshape(-1, residual.shape[-1])

            # Assign using the current codebook.
            indices = self._nearest_indices(flat.detach(), emb.weight)

            # Quantize using the same codebook state used for assignment.
            q = emb(indices).view_as(residual).detach()

            # Calculate commitment against these exact quantized vectors.
            commitment = commitment + F.mse_loss(residual, q)

            q_sum = q_sum + q
            residual = residual - q

            indices_all.append(
                indices.view(z_t.shape[0], z_t.shape[1])
            )

            # Save this stage's input residual and assignments for EMA.
            ema_data.append((flat.detach(), indices))

        # Update EMA only after all stages have finished quantizing.
        if self.training:
            for stage, (flat, indices) in enumerate(ema_data):
                self._ema_update(stage, flat, indices, allow_reset)

            self.step += 1

        # One straight-through estimator for the whole sum.
        q_st = z_t + (q_sum - z_t).detach()

        # Codebooks are updated by EMA, not gradient descent.
        codebook_loss = z.new_tensor(0.0)

        return (
            q_st.transpose(1, 2),
            torch.stack(indices_all, dim=1),
            codebook_loss,
            commitment / self.stages
        )

    def decode_indices(self, indices):
        total = None

        for stage, emb in enumerate(self.codebooks):
            q = emb(indices[:, stage])
            total = q if total is None else total + q

        return total.transpose(1, 2)