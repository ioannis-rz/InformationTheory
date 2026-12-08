from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import torch


def resample(audio, source_sr, target_sr):
    audio = np.asarray(audio, dtype=np.float32)
    if source_sr == target_sr:
        return audio

    g = gcd(source_sr, target_sr)
    return resample_poly(
        audio, target_sr // g, source_sr // g
    ).astype(np.float32)


def load_audio(path, sample_rate=16000):
    """Read an audio file as mono float32, resampled to sample_rate."""

    audio, sr = sf.read(
        str(path),
        dtype="float32",
        always_2d=True
    )

    audio = audio.mean(axis=1)
    audio = resample(audio, sr, sample_rate)

    return torch.from_numpy(
        np.clip(audio, -1.0, 1.0)
    )
