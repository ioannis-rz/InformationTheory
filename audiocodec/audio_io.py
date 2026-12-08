from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import torch


def load_audio(path, sample_rate=16000):
    """Read an audio file as mono float32, resampled to sample_rate."""

    audio, sr = sf.read(
        str(path),
        dtype="float32",
        always_2d=True
    )

    audio = audio.mean(axis=1)

    if sr != sample_rate:
        g = gcd(sr, sample_rate)
        audio = resample_poly(
            audio,
            sample_rate // g,
            sr // g
        ).astype(np.float32)

    return torch.from_numpy(
        np.clip(audio, -1.0, 1.0)
    )
