from audiocodec.audio_io import resample
from audiocodec.evaluation.metrics import compute_metrics, pcm_compression_ratio


def evaluate_codec(codec, reference, sr, lsd_floor_db=None, perceptual=True):
    """Round-trip `reference` through `codec` and measure the result.

    reference: mono float32 audio at sample rate `sr`.
    Returns (row, decoded) where row is a flat dict (one table row) and
    decoded is the codec output resampled to `sr`, before alignment.
    """

    result = codec.roundtrip(reference, sr)
    decoded = resample(result.audio, result.sample_rate, sr)

    metrics, _ = compute_metrics(
        reference, decoded, sr, lsd_floor_db=lsd_floor_db,
        perceptual=perceptual,
    )

    encoded = result.encoded

    row = {
        "Codec": codec.name,
        "Family": codec.family,
        "Rate (kbps)": encoded.kbps,
        "Rate kind": encoded.rate_kind,
        "Compression vs 16-bit PCM": pcm_compression_ratio(
            len(reference), encoded.size_bytes
        ),
        **encoded.extra,
        **metrics,
        "Encode (s)": result.encode_seconds,
        "Decode (s)": result.decode_seconds,
    }

    return row, decoded
