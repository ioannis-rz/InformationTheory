import pytest

from audiocodec.models.dpcm_entropy import (
    decode_symbols,
    deflate_decode,
    deflate_encode,
    encode_symbols,
)


def test_huffman_coder_round_trips_symbols_and_compresses_skewed_data():
    symbols = [0, 0, 0, 1, 0, 0, 2, 0] * 128

    encoded = encode_symbols(symbols, alphabet_size=4)

    assert len(encoded) < len(symbols)
    assert decode_symbols(encoded, len(symbols), alphabet_size=4) == symbols


def test_huffman_decoder_rejects_truncated_stream():
    encoded = encode_symbols([0, 1, 0, 1] * 32, alphabet_size=2)

    with pytest.raises(ValueError, match="length does not match"):
        decode_symbols(encoded[:-1], 128, alphabet_size=2)


def test_deflate_coder_round_trips_bytes():
    residuals = bytes(range(32)) * 16

    encoded = deflate_encode(residuals)

    assert deflate_decode(encoded, len(residuals)) == residuals
