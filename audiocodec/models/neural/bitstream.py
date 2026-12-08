"""The .ncodec bitstream: a small header followed by 7-bit packed indices.

This is the single place that knows the format. The layout is identical to
the one scripts/encode.py and scripts/decode.py use, so existing files stay
readable.

Header (little endian, struct "<4sBIIHHI"):
    magic "NCOD", version, sample rate, original sample count,
    number of quantizer stages, codebook size, number of frames.
Body: stages x frames indices, 7 bits each, least significant bit first.
"""
import struct
from dataclasses import dataclass

import numpy as np

HEADER_FORMAT = "<4sBIIHHI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
MAGIC = b"NCOD"
VERSION = 1
BITS_PER_INDEX = 7
MAX_CODEBOOK_SIZE = 1 << BITS_PER_INDEX


def pack_indices(indices):
    """int array of values < 128 -> bytes (7 bits per value, LSB first)."""

    flat = np.asarray(indices).reshape(-1).astype(np.int64)

    if flat.size and (flat.min() < 0 or flat.max() >= MAX_CODEBOOK_SIZE):
        raise ValueError("Index exceeds the 7-bit range.")

    bits = (
        (flat[:, None] >> np.arange(BITS_PER_INDEX)) & 1
    ).astype(np.uint8).reshape(-1)

    return np.packbits(bits, bitorder="little").tobytes()


def unpack_indices(packed, count):
    bits = np.unpackbits(
        np.frombuffer(packed, dtype=np.uint8), bitorder="little"
    )

    if bits.size < count * BITS_PER_INDEX:
        raise ValueError("Packed index data is incomplete")

    bits = bits[: count * BITS_PER_INDEX].reshape(count, BITS_PER_INDEX)

    return (bits.astype(np.int64) << np.arange(BITS_PER_INDEX)).sum(axis=1)


@dataclass(frozen=True)
class Stream:
    sample_rate: int
    num_samples: int
    codebook_size: int
    indices: np.ndarray  # [stages, frames]


def write_stream(indices, sample_rate, num_samples, codebook_size):
    indices = np.asarray(indices)

    if indices.ndim != 2:
        raise ValueError("indices must have shape [stages, frames].")

    if codebook_size > MAX_CODEBOOK_SIZE:
        raise ValueError(
            f"The 7-bit format supports codebooks up to {MAX_CODEBOOK_SIZE}."
        )

    stages, frames = indices.shape

    header = struct.pack(
        HEADER_FORMAT, MAGIC, VERSION, sample_rate, num_samples,
        stages, codebook_size, frames,
    )

    return header + pack_indices(indices)


def read_stream(data):
    if len(data) < HEADER_SIZE:
        raise ValueError("Invalid or incomplete ncodec header")

    magic, version, sample_rate, num_samples, stages, codebook_size, frames = (
        struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])
    )

    if magic != MAGIC:
        raise ValueError("Not a valid ncodec file")

    if version != VERSION:
        raise ValueError(f"Unsupported ncodec version: {version}")

    indices = unpack_indices(
        data[HEADER_SIZE:], stages * frames
    ).reshape(stages, frames)

    return Stream(sample_rate, num_samples, codebook_size, indices)


def index_entropy_kbps(indices, codebook_size, duration):
    """Zeroth-order empirical entropy of the indices, in kbps.

    The rate an ideal per-stage entropy coder with no temporal context could
    reach on this particular signal. An estimate for that signal, not a
    property of the codec, and it ignores the header.
    """

    indices = np.asarray(indices)
    stages, frames = indices.shape

    total_bits = 0.0

    for stage in range(stages):
        counts = np.bincount(
            indices[stage], minlength=codebook_size
        ).astype(float)

        p = counts[counts > 0] / counts.sum()
        total_bits += float(-(p * np.log2(p)).sum()) * frames

    return total_bits / max(duration, 1e-9) / 1000