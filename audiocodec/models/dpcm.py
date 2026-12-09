"""Rate-targeted first-order DPCM with block-adaptive residual quantization."""
import struct

import numpy as np

from audiocodec.Base import Codec, EncodedAudio, check_audio
from audiocodec.models.dpcm_entropy import (
    decode_symbols,
    deflate_decode,
    deflate_encode,
    encode_symbols,
)


_MAGIC = b"DPCM"
_VERSION = 3
_HEADER = struct.Struct("<4sBIQHBIB")
_BLOCK_HEADER = struct.Struct("<ff")
_BLOCK_SIZE = 256
_MIN_BITS = 2
_MAX_BITS = 8
_MODE_RAW = 0
_MODE_HUFFMAN = 1
_MODE_DEFLATE = 2


def _pack_codes(codes, bits):
    if not codes:
        return b""

    values = np.asarray(codes, dtype=np.int16) & ((1 << bits) - 1)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.int16)
    packed_bits = ((values[:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(packed_bits.reshape(-1), bitorder="big").tobytes()


def _unpack_codes(data, count, bits):
    bit_count = count * bits
    unpacked = np.unpackbits(
        np.frombuffer(data, dtype=np.uint8), bitorder="big"
    )[:bit_count]
    powers = 1 << np.arange(bits - 1, -1, -1, dtype=np.int16)
    values = unpacked.reshape(count, bits).astype(np.int16) @ powers
    sign = 1 << (bits - 1)
    return np.where(values >= sign, values - (1 << bits), values)


class DpcmCodec(Codec):
    """Block-adaptive DPCM with selectable lossless entropy coding.

    Each block stores its first sample and a scale for the quantized
    prediction residuals. Candidate quantizer widths are compared by actual
    payload rate against the requested target. The predictor uses the
    previous reconstructed sample, so encoder and decoder remain synchronized.
    """

    family = "DPCM"

    def __init__(self, target_kbps=64, entropy_coder="huffman"):
        if not np.isfinite(target_kbps) or target_kbps <= 0:
            raise ValueError("DPCM target bitrate must be a positive number.")
        if entropy_coder not in {"huffman", "deflate"}:
            raise ValueError("DPCM entropy coder must be 'huffman' or 'deflate'.")

        self.target_kbps = float(target_kbps)
        self.entropy_coder = entropy_coder
        self.name = (
            f"DPCM ({entropy_coder}, target {self.target_kbps:g} kbps)"
        )

    @staticmethod
    def _encode_candidate(audio, sample_rate, bits, entropy_coder):
        num_samples = len(audio)
        block_size = _BLOCK_SIZE
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        block_metadata = bytearray()
        all_codes = []

        for start in range(0, num_samples, block_size):
            block = audio[start:start + block_size]
            max_delta = (
                float(np.max(np.abs(np.diff(block.astype(np.float64)))))
                if len(block) > 1 else 0.0
            )
            scale = (
                np.float32(max_delta / (qmax - 0.5))
                if max_delta else np.float32(0.0)
            )
            scale_value = float(scale)
            previous = np.float32(block[0])

            for sample in block[1:]:
                residual = np.float32(sample) - previous
                code = (
                    int(np.rint(float(residual) / scale_value))
                    if scale_value else 0
                )
                code = min(qmax, max(qmin, code))
                previous = np.float32(np.clip(
                    previous + code * scale_value, -1.0, 1.0
                ))
                all_codes.append(code)

            block_metadata.extend(
                _BLOCK_HEADER.pack(scale_value, float(block[0]))
            )

        packed_codes = _pack_codes(all_codes, bits)
        if entropy_coder == "huffman":
            symbols = [code - qmin for code in all_codes]
            entropy_codes = encode_symbols(symbols, 1 << bits)
            mode = _MODE_HUFFMAN
        else:
            entropy_codes = deflate_encode(packed_codes)
            mode = _MODE_DEFLATE

        if len(entropy_codes) < len(packed_codes):
            coded_codes = entropy_codes
        else:
            coded_codes = packed_codes
            mode = _MODE_RAW
        payload = _HEADER.pack(
            _MAGIC,
            _VERSION,
            int(sample_rate),
            num_samples,
            block_size,
            bits,
            len(coded_codes),
            mode,
        ) + bytes(block_metadata) + coded_codes
        actual_kbps = len(payload) * 8 * sample_rate / num_samples / 1000

        return payload, actual_kbps, len(packed_codes), len(coded_codes)

    def encode(self, audio, sample_rate):
        audio = check_audio(audio)
        if not np.isfinite(audio).all():
            raise ValueError("DPCM input contains NaN or infinity.")
        if not 0 < sample_rate <= 0xFFFFFFFF:
            raise ValueError("Sample rate must be a positive 32-bit integer.")

        audio = np.clip(audio, -1.0, 1.0)
        candidates = [
            (
                bits,
                *self._encode_candidate(
                    audio, sample_rate, bits, self.entropy_coder
                )
            )
            for bits in range(_MIN_BITS, _MAX_BITS + 1)
        ]
        bits, payload, actual_kbps, packed_size, compressed_size = min(
            candidates,
            key=lambda candidate: (
                abs(candidate[2] - self.target_kbps),
                candidate[0],
            ),
        )

        return EncodedAudio(
            int(sample_rate),
            len(audio),
            payload=payload,
            extra={
                "Target bitrate (kbps)": self.target_kbps,
                "Residual bits/sample": bits,
                "Entropy compression ratio": (
                    packed_size / max(1, compressed_size)
                ),
            },
        )

    def decode(self, encoded):
        payload = encoded.payload
        if payload is None or len(payload) < _HEADER.size:
            raise ValueError("DPCM bitstream is missing or truncated.")

        (
            magic,
            version,
            sample_rate,
            num_samples,
            block_size,
            bits,
            coded_size,
            mode,
        ) = _HEADER.unpack_from(payload)
        if magic != _MAGIC or version != _VERSION:
            raise ValueError("Unrecognized DPCM bitstream.")
        if sample_rate == 0 or num_samples == 0:
            raise ValueError("Invalid sample rate or sample count in bitstream.")
        if not 2 <= block_size <= 65535 or not 2 <= bits <= 8:
            raise ValueError("Invalid DPCM settings in bitstream.")
        if mode not in (_MODE_RAW, _MODE_HUFFMAN, _MODE_DEFLATE):
            raise ValueError("Unsupported DPCM residual coding mode.")

        block_count = (num_samples + block_size - 1) // block_size
        metadata_end = _HEADER.size + block_count * _BLOCK_HEADER.size
        expected_end = metadata_end + coded_size
        if expected_end > len(payload):
            raise ValueError("DPCM bitstream is truncated.")
        if expected_end < len(payload):
            raise ValueError("DPCM bitstream contains trailing data.")

        code_count = num_samples - block_count
        raw_size = (code_count * bits + 7) // 8
        coded_codes = payload[metadata_end:expected_end]
        if mode == _MODE_HUFFMAN:
            symbols = decode_symbols(coded_codes, code_count, 1 << bits)
            qmin = -(1 << (bits - 1))
            codes = np.asarray(symbols, dtype=np.int16) + qmin
        elif mode == _MODE_DEFLATE:
            packed_codes = deflate_decode(coded_codes, raw_size)
            codes = _unpack_codes(packed_codes, code_count, bits)
        elif len(coded_codes) == raw_size:
            packed_codes = coded_codes
            codes = _unpack_codes(packed_codes, code_count, bits)
        else:
            raise ValueError("Invalid raw DPCM residual size.")
        output = np.empty(num_samples, dtype=np.float32)
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        offset = _HEADER.size
        output_start = 0

        for _ in range(block_count):
            scale, seed = _BLOCK_HEADER.unpack_from(payload, offset)
            offset += _BLOCK_HEADER.size
            count = min(block_size, num_samples - output_start)
            if (
                not np.isfinite(scale) or scale < 0
                or not np.isfinite(seed) or not -1.0 <= seed <= 1.0
            ):
                raise ValueError("Invalid scale or predictor seed in bitstream.")

            previous = np.float32(seed)
            output[output_start] = previous
            block_codes = codes[:count - 1]
            codes = codes[count - 1:]
            for index, code in enumerate(block_codes, start=1):
                if not qmin <= code <= qmax:
                    raise ValueError("Invalid residual code in bitstream.")
                previous = np.float32(np.clip(
                    previous + int(code) * scale, -1.0, 1.0
                ))
                output[output_start + index] = previous

            output_start += count

        return output, sample_rate
