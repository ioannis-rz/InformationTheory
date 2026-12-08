
import argparse
import struct
import sys
from pathlib import Path

import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from codec.model import NeuralAudioCodec
from codec.audio_data import load_audio

HEADER_FORMAT = "<4sBIIHHI"
MAGIC = b"NCOD"
VERSION = 1


def pack_indices(indices):
    packed = bytearray()
    accumulator = 0
    bits = 0

    for value in indices.flatten():
        accumulator |= int(value) << bits
        bits += 7

        while bits >= 8:
            packed.append(accumulator & 0xFF)
            accumulator >>= 8
            bits -= 8

    if bits:
        packed.append(accumulator & 0xFF)

    return bytes(packed)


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

    x = load_audio(a.input, c["sample_rate"])

    chunk = int(c["sample_rate"] * c["segment_seconds"])
    batches = []

    with torch.no_grad():
        for start in range(0, len(x), chunk):
            part = x[start:start + chunk]
            part = torch.nn.functional.pad(
                part,
                (0, max(0, chunk - len(part)))
            )

            indices = model.encode_indices(
                part[None, None].to(device)
            )

            batches.append(indices.cpu().numpy())

    indices = np.concatenate(batches, axis=2)[0].astype(np.uint8)

    if indices.max() >= 128:
        raise ValueError("Index exceeds 7-bit range")

    stages, frames = indices.shape
    packed = pack_indices(indices)

    header = struct.pack(
        HEADER_FORMAT,
        MAGIC,
        VERSION,
        c["sample_rate"],
        len(x),
        stages,
        c["codebook_size"],
        frames
    )

    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "wb") as f:
        f.write(header)
        f.write(packed)

    print(f"Saved: {output}")
    print(f"Original audio: {len(x) / c['sample_rate']:.2f} seconds")
    print(f"Indices: {stages} stages x {frames} frames")
    print(f"Packed index data: {len(packed):,} bytes")
    print(f"Total file size: {len(header) + len(packed):,} bytes")


if __name__ == "__main__":
    main()
