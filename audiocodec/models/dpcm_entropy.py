"""Custom Huffman and standard-library DEFLATE coders for DPCM residuals."""
import heapq
import struct
import zlib
from collections import Counter
from itertools import count


_BIT_LENGTH_HEADER = struct.Struct("<I")


def deflate_encode(data):
    """Compress bytes with DEFLATE through Python's standard-library zlib."""
    return zlib.compress(data, level=9)


def deflate_decode(data, expected_size):
    """Decode a bounded DEFLATE stream and validate its exact output size."""
    if expected_size < 0:
        raise ValueError("Expected residual size cannot be negative.")

    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, expected_size + 1)
    except zlib.error as exc:
        raise ValueError("Invalid DEFLATE-coded DPCM residuals.") from exc

    if (
        len(raw) != expected_size
        or not decoder.eof
        or decoder.unused_data
        or decoder.unconsumed_tail
    ):
        raise ValueError("Invalid or truncated DEFLATE-coded residuals.")

    return raw


def _code_lengths(symbols, alphabet_size):
    frequencies = Counter(symbols)
    if not frequencies:
        return [0] * alphabet_size

    sequence = count()
    nodes = []
    heap = []
    for symbol, frequency in frequencies.items():
        node_index = len(nodes)
        nodes.append((symbol, None, None))
        heapq.heappush(heap, (frequency, next(sequence), node_index))

    while len(heap) > 1:
        left_frequency, _, left = heapq.heappop(heap)
        right_frequency, _, right = heapq.heappop(heap)
        node_index = len(nodes)
        nodes.append((None, left, right))
        heapq.heappush(
            heap,
            (left_frequency + right_frequency, next(sequence), node_index),
        )

    lengths = [0] * alphabet_size
    stack = [(heap[0][2], 0)]
    while stack:
        node_index, depth = stack.pop()
        symbol, left, right = nodes[node_index]
        if symbol is not None:
            lengths[symbol] = max(1, depth)
        else:
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))

    return lengths


def _canonical_codes(lengths):
    ordered = sorted(
        (length, symbol)
        for symbol, length in enumerate(lengths)
        if length
    )
    codes = {}
    code = 0
    previous_length = 0

    for length, symbol in ordered:
        code <<= length - previous_length
        if code >= (1 << length):
            raise ValueError("Invalid Huffman code lengths.")
        codes[symbol] = (code, length)
        code += 1
        previous_length = length

    return codes


def encode_symbols(symbols, alphabet_size):
    """Encode integer symbols and include a per-stream Huffman length table."""
    symbols = list(symbols)
    if not 1 <= alphabet_size <= 256:
        raise ValueError("Huffman alphabet size must be between 1 and 256.")
    if any(not 0 <= symbol < alphabet_size for symbol in symbols):
        raise ValueError("Symbol is outside the Huffman alphabet.")

    lengths = _code_lengths(symbols, alphabet_size)
    codes = _canonical_codes(lengths)
    output = bytearray()
    accumulator = 0
    buffered_bits = 0
    bit_length = 0

    for symbol in symbols:
        code, length = codes[symbol]
        accumulator = (accumulator << length) | code
        buffered_bits += length
        bit_length += length

        while buffered_bits >= 8:
            buffered_bits -= 8
            output.append((accumulator >> buffered_bits) & 0xFF)
            accumulator &= (1 << buffered_bits) - 1

    if buffered_bits:
        output.append(accumulator << (8 - buffered_bits))

    return (
        _BIT_LENGTH_HEADER.pack(bit_length)
        + bytes(lengths)
        + bytes(output)
    )


def decode_symbols(data, symbol_count, alphabet_size):
    """Decode a Huffman stream with its stored per-symbol code lengths."""
    if not 1 <= alphabet_size <= 256 or symbol_count < 0:
        raise ValueError("Invalid Huffman alphabet or symbol count.")
    minimum_size = _BIT_LENGTH_HEADER.size + alphabet_size
    if len(data) < minimum_size:
        raise ValueError("Huffman stream is truncated.")

    (bit_length,) = _BIT_LENGTH_HEADER.unpack_from(data)
    lengths_start = _BIT_LENGTH_HEADER.size
    lengths = data[lengths_start:lengths_start + alphabet_size]
    packed = data[minimum_size:]
    expected_packed_size = (bit_length + 7) // 8
    if len(packed) != expected_packed_size:
        raise ValueError("Huffman bitstream length does not match its header.")
    if symbol_count == 0:
        if bit_length or any(lengths):
            raise ValueError("Unexpected Huffman data for an empty stream.")
        return []
    if not any(lengths):
        raise ValueError("Huffman stream has no symbol codes.")
    if bit_length % 8 and packed:
        unused_mask = (1 << (8 - bit_length % 8)) - 1
        if packed[-1] & unused_mask:
            raise ValueError("Huffman padding bits must be zero.")

    codes = _canonical_codes(lengths)
    decode_table = {
        (length, code): symbol
        for symbol, (code, length) in codes.items()
    }
    max_length = max(lengths)
    output = []
    bit_position = 0

    for _ in range(symbol_count):
        code = 0
        for length in range(1, max_length + 1):
            if bit_position >= bit_length:
                raise ValueError("Huffman stream ended before all symbols.")
            byte = packed[bit_position // 8]
            shift = 7 - bit_position % 8
            code = (code << 1) | ((byte >> shift) & 1)
            bit_position += 1
            symbol = decode_table.get((length, code))
            if symbol is not None:
                output.append(symbol)
                break
        else:
            raise ValueError("Invalid Huffman code in stream.")

    if bit_position != bit_length:
        raise ValueError("Huffman stream contains extra encoded symbols.")

    return output
