
from pathlib import Path
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import torch
from torch.utils.data import Dataset


def load_audio(path, sample_rate=16000):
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


class WavFolderDataset(Dataset):
    def __init__(
        self,
        folder,
        sample_rate=16000,
        segment_seconds=1.0,
        paths=None,
        random_crop=True
    ):
        folder = Path(folder)

        if paths is None:
            self.paths = sorted(
                list(folder.rglob("*.flac")) +
                list(folder.rglob("*.wav"))
            )
        else:
            self.paths = sorted(paths)

        if not self.paths:
            raise FileNotFoundError(
                f"No audio files found under: {folder}"
            )

        self.sample_rate = sample_rate
        self.segment_length = int(
            sample_rate * segment_seconds
        )
        self.random_crop = random_crop

        print(f"Found {len(self.paths)} audio files")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        audio = load_audio(
            self.paths[idx % len(self.paths)],
            self.sample_rate
        )

        n = audio.numel()

        if n >= self.segment_length:
            if self.random_crop:
                start = torch.randint(
                    0,
                    n - self.segment_length + 1,
                    (1,)
                ).item()
            else:
                start = 0

            audio = audio[
                start:start + self.segment_length
            ]

        else:
            audio = torch.nn.functional.pad(
                audio,
                (0, self.segment_length - n)
            )

        return audio.unsqueeze(0)
