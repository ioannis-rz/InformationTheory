import numpy as np
import pytest

from audiocodec.Base import Codec, EncodedAudio
from audiocodec.evaluation.alignment import apply_delay, estimate_delay
from audiocodec.evaluation.metrics import compute_metrics, log_spectral_distance
from audiocodec.evaluation.runner import evaluate_codec


def noise(n=32000, seed=0):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32) * 0.1


def test_delay_is_recovered():
    x = noise()
    y = np.concatenate([np.zeros(1105, np.float32), x])

    lag = estimate_delay(x, y)
    a, b = apply_delay(x, y, lag)

    assert lag == -1105
    assert np.abs(a - b).max() == 0.0


def test_identical_signal_is_perfect():
    x = noise()
    m, _ = compute_metrics(x, x.copy(), 16000, perceptual=False)

    assert m["SNR (dB)"] > 100
    assert m["LSD (dB)"] == pytest.approx(0.0, rel=1e-6) or m["LSD (dB)"] < 1e-3
    assert m["Delay (ms)"] == 0.0


def test_delayed_copy_is_scored_as_good():
    x = noise()
    y = np.concatenate([np.zeros(700, np.float32), x])
    m, _ = compute_metrics(x, y, 16000, perceptual=False)

    assert m["SNR (dB)"] > 100
    assert m["Delay (ms)"] == pytest.approx(700 / 16000 * 1000)


def test_lsd_floor_ignores_inaudible_bands():
    sr = 16000
    t = np.arange(32000) / sr
    x = (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    x = x + 1e-5 * noise()                      # faint background, far below peak
    y = (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)  # background removed

    plain = log_spectral_distance(x, y, sr, floor_db=None)
    clamped = log_spectral_distance(x, y, sr, floor_db=60)

    assert clamped < plain


class HalfCodec(Codec):
    """Test codec: output is the input at half amplitude, real payload."""

    name, family = "Half", "test"

    def encode(self, audio, sample_rate):
        return EncodedAudio(sample_rate, len(audio), payload=bytes(100))

    def decode(self, encoded):
        return noise(encoded.num_samples) * 0.5, encoded.sample_rate


def test_runner_builds_a_complete_row():
    ref = noise()
    row, decoded = evaluate_codec(HalfCodec(), ref, 16000, perceptual=False)

    for key in ("Codec", "Family", "Rate (kbps)", "Rate kind",
                "Compression vs 16-bit PCM", "SNR (dB)", "LSD (dB)",
                "Delay (ms)", "Encode (s)", "Decode (s)"):
        assert key in row

    assert row["Rate kind"] == "actual"
    assert len(decoded) == len(ref)
