from pathlib import Path

import torch
from torch.utils.data import Dataset

from audiocodec.audio_io import load_audio

class WavFolderDataset(Dataset):
    def __init__(
        self,
        folder,
        sample_rate=16000,
        segment_seconds=1.0,
        paths=None,
        random_crop=True,
        repeats=1,
        cache=True,
        eval_crops=1
    ):
        """
        repeats:    each file appears `repeats` times per epoch, with a
                    different random crop each time (more steps per epoch).
                    Only used when random_crop is True.
        cache:      decode and resample every file once and keep it in RAM
                    (about 1.2 GB for LibriSpeech dev-clean at 16 kHz).
        eval_crops: only used when random_crop is False. Each file yields this
                    many crops at evenly spaced, deterministic offsets from
                    the start to the end of the file, instead of just the
                    first segment (which is often leading silence).
        """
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
        self.repeats = max(1, int(repeats))
        self.eval_crops = max(1, int(eval_crops))

        print(f"Found {len(self.paths)} audio files")

        self.cache = None

        if cache:
            print("Caching audio in RAM...", flush=True)
            self.cache = [
                load_audio(p, sample_rate) for p in self.paths
            ]
            print("Audio cache ready.", flush=True)

    def __len__(self):
        per_file = self.repeats if self.random_crop else self.eval_crops
        return len(self.paths) * per_file

    def __getitem__(self, idx):
        i = idx % len(self.paths)
        k = (idx // len(self.paths)) % self.eval_crops

        if self.cache is not None:
            audio = self.cache[i]
        else:
            audio = load_audio(self.paths[i], self.sample_rate)

        n = audio.numel()

        if n >= self.segment_length:
            if self.random_crop:
                start = torch.randint(
                    0,
                    n - self.segment_length + 1,
                    (1,)
                ).item()
            elif self.eval_crops > 1:
                span = n - self.segment_length
                start = round(span * k / (self.eval_crops - 1))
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
