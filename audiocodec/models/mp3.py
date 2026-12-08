import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from audiocodec.Base import Codec, EncodedAudio, check_audio

# Sample rates the MP3 format supports.
MP3_SAMPLE_RATES = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000}


def find_ffmpeg():
    """Return a path to ffmpeg: the one on PATH, else imageio-ffmpeg's."""

    on_path = shutil.which("ffmpeg")

    if on_path:
        return on_path

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "FFmpeg not found. Install it and put it on PATH, or run: "
            "python -m pip install imageio-ffmpeg"
        ) from exc


def normalize_bitrate(bitrate):
    """Accept 64, '64' or '64k' and return '64k'."""

    text = str(bitrate).strip().lower().rstrip("k")

    if not text.isdigit() or int(text) <= 0:
        raise ValueError(f"Invalid MP3 bitrate: {bitrate!r}")

    return f"{int(text)}k"


class Mp3Codec(Codec):
    """MP3 through FFmpeg (libmp3lame). The payload is the real .mp3 file,
    so the reported rate is the actual file size."""

    family = "MP3"

    def __init__(self, bitrate="64k", ffmpeg=None):
        self.bitrate = normalize_bitrate(bitrate)
        self.name = f"MP3 ({self.bitrate})"
        self._ffmpeg = ffmpeg

    @property
    def ffmpeg(self):
        if self._ffmpeg is None:
            self._ffmpeg = find_ffmpeg()

        return self._ffmpeg

    def warmup(self):
        self.ffmpeg

    def _run(self, args):
        result = subprocess.run(
            [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", *args],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr or "FFmpeg failed.")

    def encode(self, audio, sample_rate):
        audio = check_audio(audio)

        if sample_rate not in MP3_SAMPLE_RATES:
            raise ValueError(
                f"MP3 does not support {sample_rate} Hz audio; "
                f"use one of {sorted(MP3_SAMPLE_RATES)}."
            )

        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "input.wav"
            mp3 = Path(td) / "encoded.mp3"

            sf.write(str(wav), audio, sample_rate, subtype="FLOAT")

            self._run(["-i", str(wav), "-vn", "-ac", "1", "-ar", str(sample_rate),
                       "-b:a", self.bitrate, str(mp3)])

            payload = mp3.read_bytes()

        return EncodedAudio(sample_rate, len(audio), payload=payload)

    def decode(self, encoded):
        with tempfile.TemporaryDirectory() as td:
            mp3 = Path(td) / "encoded.mp3"
            wav = Path(td) / "decoded.wav"

            mp3.write_bytes(encoded.payload)

            self._run(["-i", str(mp3), "-ac", "1", str(wav)])

            audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)

        return audio.mean(axis=1), sr
