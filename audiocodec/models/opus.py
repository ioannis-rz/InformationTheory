import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from audiocodec.Base import Codec, EncodedAudio, check_audio
from audiocodec.models.mp3 import find_ffmpeg

OPUS_SAMPLE_RATES = {8000, 12000, 16000, 24000, 48000}


def normalize_bitrate(bitrate):
    """Accept 16, '16' or '16k' and return '16k'."""

    text = str(bitrate).strip().lower().rstrip("k")

    if not text.isdigit() or int(text) <= 0:
        raise ValueError(f"Invalid Opus bitrate: {bitrate!r}")

    return f"{int(text)}k"


class OpusCodec(Codec):
    """Opus through FFmpeg's libopus encoder, measured from its Ogg payload."""

    family = "Opus"

    def __init__(self, bitrate="32k", ffmpeg=None):
        self.bitrate = normalize_bitrate(bitrate)
        self.name = f"Opus ({self.bitrate})"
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

        if sample_rate not in OPUS_SAMPLE_RATES:
            raise ValueError(
                f"Opus does not support {sample_rate} Hz audio; "
                f"use one of {sorted(OPUS_SAMPLE_RATES)}."
            )

        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "input.wav"
            ogg = Path(td) / "encoded.ogg"

            sf.write(str(wav), audio, sample_rate, subtype="FLOAT")

            self._run([
                "-i", str(wav), "-vn", "-ac", "1", "-ar", str(sample_rate),
                "-c:a", "libopus", "-b:a", self.bitrate, str(ogg),
            ])

            payload = ogg.read_bytes()

        return EncodedAudio(sample_rate, len(audio), payload=payload)

    def decode(self, encoded):
        with tempfile.TemporaryDirectory() as td:
            ogg = Path(td) / "encoded.ogg"
            wav = Path(td) / "decoded.wav"

            ogg.write_bytes(encoded.payload)

            self._run(["-i", str(ogg), "-ac", "1", str(wav)])

            audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)

        return audio.mean(axis=1), sr
