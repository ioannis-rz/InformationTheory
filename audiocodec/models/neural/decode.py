
import argparse
import struct
import sys
from pathlib import Path

import torch
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from codec.model import NeuralAudioCodec


HEADER_FORMAT = "<4sBIIHHI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
MAGIC = b"NCOD"
VERSION = 1


def unpack_indices(data, count):
    indices = np.empty(count, dtype=np.uint8)

    accumulator = 0
    bits = 0
    pos = 0

    for byte in data:
        accumulator |= byte << bits
        bits += 8

        while bits >= 7 and pos < count:
            indices[pos] = accumulator & 0x7F
            accumulator >>= 7
            bits -= 7
            pos += 1

    if pos != count:
        raise ValueError("Packed index data is incomplete")

    return indices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(
        a.checkpoint,
        map_location=device,
        weights_only=False
    )

    c = state["config"]

    model = NeuralAudioCodec(
        tuple(c["channels"]),
        c["latent_dim"],
        c["num_quantizers"],
        c["codebook_size"]
    ).to(device)

    model.load_state_dict(state["model_state_dict"])
    model.eval()

    with open(a.input, "rb") as f:
        header = f.read(HEADER_SIZE)

        if len(header) != HEADER_SIZE:
            raise ValueError("Invalid or incomplete ncodec header")

        magic, version, sample_rate, original_samples, stages, codebook_size, frames = (
            struct.unpack(HEADER_FORMAT, header)
        )

        if magic != MAGIC:
            raise ValueError("Not a valid ncodec file")

        if version != VERSION:
            raise ValueError(f"Unsupported ncodec version: {version}")

        if sample_rate != c["sample_rate"]:
            raise ValueError("Sample rate does not match checkpoint")

        if stages != c["num_quantizers"]:
            raise ValueError("Quantizer count does not match checkpoint")

        if codebook_size != c["codebook_size"]:
            raise ValueError("Codebook size does not match checkpoint")

        packed = f.read()

    count = stages * frames
    indices = unpack_indices(packed, count)
    indices = indices.reshape(1, stages, frames)

    indices = torch.from_numpy(indices.astype(np.int64)).to(device)

    with torch.no_grad():
        # Convert indices back to quantized latent representation.
        z = model.quantizer.decode_indices(indices)

        # Reconstruct the waveform.
        reconstructed = model.decoder(z)

    audio = reconstructed.squeeze().cpu().numpy()
    audio = audio[:original_samples]

    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    sf.write(output, audio, sample_rate)

    print(f"Decoded: {output}")
    print(f"Duration: {len(audio) / sample_rate:.2f} seconds")


if __name__ == "__main__":
    main()
