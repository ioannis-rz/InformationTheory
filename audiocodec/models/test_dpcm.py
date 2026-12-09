import numpy as np
import pytest

from audiocodec.Base import EncodedAudio
from audiocodec.evaluation.runner import evaluate_codec
from audiocodec.models.dpcm import DpcmCodec


@pytest.mark.parametrize("entropy_coder", ["huffman", "deflate"])
def test_dpcm_round_trip_has_measured_payload_rate(entropy_coder):
    sample_rate = 16000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    audio = (0.7 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)

    row, decoded = evaluate_codec(
        DpcmCodec(target_kbps=64, entropy_coder=entropy_coder),
        audio,
        sample_rate,
        perceptual=False,
    )

    assert len(decoded) == len(audio)
    assert row["Rate kind"] == "actual"
    assert row["Rate (kbps)"] > 0
    assert row["Target bitrate (kbps)"] == 64
    assert entropy_coder in row["Codec"]
    assert 2 <= row["Residual bits/sample"] <= 8
    assert row["Entropy compression ratio"] > 0
    assert row["SNR (dB)"] > 15


def test_higher_target_bitrate_reduces_error():
    time = np.arange(4096, dtype=np.float32) / 16000
    audio = (0.7 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)

    reconstructions = []
    for bitrate in (32, 128):
        codec = DpcmCodec(target_kbps=bitrate)
        encoded = codec.encode(audio, 16000)
        decoded, _ = codec.decode(encoded)
        reconstructions.append(decoded)

    mse_low = np.mean((audio - reconstructions[0]) ** 2)
    mse_high = np.mean((audio - reconstructions[1]) ** 2)
    assert mse_high < mse_low


def test_low_target_uses_entropy_coded_payload():
    codec = DpcmCodec(target_kbps=16)
    encoded = codec.encode(np.zeros(16000, dtype=np.float32), 16000)

    assert encoded.kbps > 0
    assert encoded.extra["Entropy compression ratio"] >= 1


def test_dpcm_rejects_truncated_payload():
    codec = DpcmCodec()
    encoded = codec.encode(np.zeros(128, dtype=np.float32), 16000)
    truncated = EncodedAudio(
        encoded.sample_rate,
        encoded.num_samples,
        payload=encoded.payload[:-1],
    )

    with pytest.raises(ValueError, match="truncated"):
        codec.decode(truncated)
