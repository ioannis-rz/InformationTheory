import numpy as np
import pytest
import soundfile as sf

from audiocodec.models.opus import OpusCodec


def test_opus_encode_and_decode_use_real_payload(monkeypatch):
    codec = OpusCodec("24", ffmpeg="ffmpeg")
    calls = []

    def fake_run(args):
        calls.append(args)
        output_path = args[-1]

        if output_path.endswith(".ogg"):
            with open(output_path, "wb") as output:
                output.write(b"ogg opus payload")
        else:
            sf.write(
                output_path,
                np.array([0.25, -0.25], dtype=np.float32),
                16000,
                subtype="FLOAT",
            )

    monkeypatch.setattr(codec, "_run", fake_run)

    encoded = codec.encode(np.zeros(16000, dtype=np.float32), 16000)
    decoded, sample_rate = codec.decode(encoded)

    assert codec.name == "Opus (24k)"
    assert encoded.payload == b"ogg opus payload"
    assert encoded.rate_kind == "actual"
    assert calls[0][calls[0].index("-c:a") + 1] == "libopus"
    assert calls[0][calls[0].index("-b:a") + 1] == "24k"
    assert sample_rate == 16000
    np.testing.assert_allclose(decoded, [0.25, -0.25])


@pytest.mark.parametrize("bitrate", ["0", "fast", "-24"])
def test_opus_rejects_invalid_bitrate(bitrate):
    with pytest.raises(ValueError, match="Invalid Opus bitrate"):
        OpusCodec(bitrate)


def test_opus_rejects_unsupported_sample_rate():
    codec = OpusCodec(ffmpeg="ffmpeg")

    with pytest.raises(ValueError, match="does not support 44100 Hz"):
        codec.encode(np.zeros(10, dtype=np.float32), 44100)
