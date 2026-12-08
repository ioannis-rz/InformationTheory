"""The common interface every codec in this project implements.

MP3, EnCodec and the neural prototype all look the same from the outside:

    codec.encode(audio, sr)  -> EncodedAudio
    codec.decode(encoded)    -> (audio, sr)

so the comparison app can loop over a list of codecs instead of having a
separate block of code for each one.

Audio convention: a 1-D float32 numpy array, mono, values in [-1, 1].
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, Optional, Tuple

import numpy as np


def check_audio(audio, name="audio"):
    """Validate and normalise the audio convention (mono float32, 1-D)."""

    audio = np.asarray(audio)

    if audio.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D mono audio, got shape {audio.shape}."
        )

    if audio.size == 0:
        raise ValueError(f"{name} is empty.")

    return audio.astype(np.float32, copy=False)


@dataclass(frozen=True)
class EncodedAudio:
    """What a codec produces when it encodes a signal.

    payload:        the bytes that would be stored or transmitted, or None
                    when the codec has no real bitstream (see nominal_kbps).
    sample_rate:    sample rate of the audio that was passed to encode().
    num_samples:    number of samples in that audio.
    nominal_kbps:   the codec's configured rate, used only when there is no
                    payload (for example EnCodec's bandwidth setting).
    state:          opaque codec-specific object that decode() needs when
                    there is no payload (for example in-memory EnCodec frames).
    extra:          codec-specific numbers to show next to the metrics, such
                    as an entropy estimate.
    """

    sample_rate: int
    num_samples: int
    payload: Optional[bytes] = None
    nominal_kbps: Optional[float] = None
    state: Any = None
    extra: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.payload is None and self.nominal_kbps is None:
            raise ValueError(
                "EncodedAudio needs a payload or a nominal_kbps."
            )

    @property
    def duration(self):
        return self.num_samples / self.sample_rate

    @property
    def rate_kind(self):
        """'actual' when computed from real bytes, else 'nominal'."""

        return "actual" if self.payload is not None else "nominal"

    @property
    def size_bytes(self):
        if self.payload is not None:
            return len(self.payload)

        return int(self.duration * self.nominal_kbps * 1000 / 8)

    @property
    def kbps(self):
        return self.size_bytes * 8 / max(self.duration, 1e-9) / 1000


@dataclass(frozen=True)
class RoundTrip:
    """The result of encoding and then decoding one signal."""

    audio: np.ndarray
    sample_rate: int
    encoded: EncodedAudio
    encode_seconds: float
    decode_seconds: float


class Codec(ABC):
    """Base class for every codec."""

    #: Label shown in tables and plots, for example "MP3 (64k)".
    name: str = "codec"

    #: Group used for colours in the rate-quality plot, for example "MP3".
    family: str = "codec"

    def warmup(self):
        """Load models and run a dummy pass, so timings exclude start-up.

        The default does nothing; codecs with a model override it.
        """

    @abstractmethod
    def encode(self, audio, sample_rate) -> EncodedAudio:
        """Compress mono float32 audio."""

    @abstractmethod
    def decode(self, encoded) -> Tuple[np.ndarray, int]:
        """Return (audio, sample_rate). The output may differ in length
        and sample rate from the input; the evaluation code aligns it."""

    def roundtrip(self, audio, sample_rate) -> RoundTrip:
        """Encode then decode, timing each half separately."""

        audio = check_audio(audio)

        t0 = perf_counter()
        encoded = self.encode(audio, sample_rate)
        encode_seconds = perf_counter() - t0

        t0 = perf_counter()
        decoded, decoded_sr = self.decode(encoded)
        decode_seconds = perf_counter() - t0

        return RoundTrip(
            audio=check_audio(decoded, "decoded audio"),
            sample_rate=decoded_sr,
            encoded=encoded,
            encode_seconds=encode_seconds,
            decode_seconds=decode_seconds,
        )

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"
