from math import gcd
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from audiocodec.Base import Codec, EncodedAudio, check_audio

from audiocodec.models.neural.bitstream import (
    MAX_CODEBOOK_SIZE,
    index_entropy_kbps,
    read_stream,
    write_stream,
)
from audiocodec.models.neural.model import NeuralAudioCodec


def _resample(audio, source_sr, target_sr):
    if source_sr == target_sr:
        return audio.astype(np.float32)

    g = gcd(source_sr, target_sr)

    return resample_poly(
        audio, target_sr // g, source_sr // g
    ).astype(np.float32)


def load_neural_model(checkpoint, device):
    """Build the model from a checkpoint. Returns (model, config)."""

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = state["config"]

    model = NeuralAudioCodec(
        tuple(cfg["channels"]),
        cfg["latent_dim"],
        cfg["num_quantizers"],
        cfg["codebook_size"],
        vq_dim=cfg.get("vq_dim"),
        encoder_norm=cfg.get("encoder_norm", True),
    ).to(device)

    model.load_state_dict(state["model_state_dict"])
    model.eval()

    return model, cfg


class NeuralCodec(Codec):
    """The trained prototype. The payload is a real .ncodec bitstream
    (header + 7-bit packed indices), so the reported rate is actual."""

    family = "Neural (yours)"

    # (checkpoint path, modification time in ns, size, device) -> model/config
    _cache = {}

    def __init__(self, checkpoint, name="Your Neural Codec",
                 device=None, batch_chunks=16):
        self.checkpoint = Path(checkpoint)
        self.name = name
        self._device = device
        self.batch_chunks = batch_chunks

    def _load(self):
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}")

        device = torch.device(
            self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        stat = self.checkpoint.stat()
        key = (str(self.checkpoint.resolve()), stat.st_mtime_ns,
               stat.st_size, str(device))

        if key not in NeuralCodec._cache:
            NeuralCodec._cache[key] = load_neural_model(self.checkpoint, device)

        model, cfg = NeuralCodec._cache[key]

        return model, cfg, device

    @property
    def device(self):
        return self._load()[2]

    def warmup(self):
        model, cfg, device = self._load()
        chunk = int(cfg["sample_rate"] * cfg["segment_seconds"])

        with torch.inference_mode():
            idx = model.encode_indices(torch.zeros(1, 1, chunk, device=device))
            model.decode_latent(model.quantizer.decode_indices(idx))

    def encode(self, audio, sample_rate):
        audio = check_audio(audio)
        model, cfg, device = self._load()

        if cfg["codebook_size"] > MAX_CODEBOOK_SIZE:
            raise ValueError("The 7-bit format supports codebooks up to 128.")

        model_sr = cfg["sample_rate"]
        x = torch.from_numpy(_resample(audio, sample_rate, model_sr))
        n = len(x)

        chunk = int(model_sr * cfg["segment_seconds"])
        x = torch.nn.functional.pad(x, (0, (-n) % chunk))
        chunks = x.view(-1, 1, chunk)

        parts = []

        with torch.inference_mode():
            for i in range(0, chunks.shape[0], self.batch_chunks):
                batch = chunks[i:i + self.batch_chunks].to(device)
                parts.append(model.encode_indices(batch).cpu().numpy())

        idx = np.concatenate(parts, axis=0)                 # [chunks, stages, T]
        idx = idx.transpose(1, 0, 2).reshape(idx.shape[1], -1)  # [stages, frames]

        payload = write_stream(idx, model_sr, n, cfg["codebook_size"])

        return EncodedAudio(
            sample_rate,
            len(audio),
            payload=payload,
            extra={
                "Entropy-bound rate (kbps)": index_entropy_kbps(
                    idx, cfg["codebook_size"], n / model_sr
                )
            },
        )

    def decode(self, encoded):
        model, cfg, device = self._load()

        stream = read_stream(encoded.payload)
        stages, frames = stream.indices.shape

        frames_per_chunk = (
            int(cfg["sample_rate"] * cfg["segment_seconds"])
            // (2 ** len(cfg["channels"]))
        )

        if frames % frames_per_chunk:
            raise ValueError("Frame count is not a whole number of chunks.")

        chunks = stream.indices.reshape(
            stages, -1, frames_per_chunk
        ).transpose(1, 0, 2)

        outs = []

        with torch.inference_mode():
            for i in range(0, chunks.shape[0], self.batch_chunks):
                idx = torch.from_numpy(
                    np.ascontiguousarray(chunks[i:i + self.batch_chunks])
                ).long().to(device)

                z = model.quantizer.decode_indices(idx)
                outs.append(model.decode_latent(z)[:, 0, :].cpu().numpy())

        audio = np.concatenate(outs, axis=0).reshape(-1)[:stream.num_samples]

        # Return at the sample rate of the original input.
        return (
            _resample(audio, stream.sample_rate, encoded.sample_rate),
            encoded.sample_rate,
        )