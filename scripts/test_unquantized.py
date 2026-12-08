
import argparse
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F

from audiocodec.models.neural.model import NeuralAudioCodec
from audiocodec.audio_io import load_audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="output/unquantized.wav")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    state = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False
    )
    config = state["config"]

    # Rebuild model
    model = NeuralAudioCodec(
        tuple(config["channels"]),
        config["latent_dim"],
        config["num_quantizers"],
        config["codebook_size"]
    ).to(device)

    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # Load audio
    audio = load_audio(args.input, config["sample_rate"])
    original_samples = len(audio)

    chunk_size = int(
        config["sample_rate"] * config["segment_seconds"]
    )

    reconstructed_chunks = []

    # Encode and decode WITHOUT quantization
    with torch.no_grad():
        for start in range(0, original_samples, chunk_size):
            chunk = audio[start:start + chunk_size]

            chunk = F.pad(
                chunk,
                (0, max(0, chunk_size - len(chunk)))
            )

            x = torch.tensor(
                chunk,
                dtype=torch.float32,
                device=device
            )[None, None, :]

            latent = model.encoder(x)
            reconstructed = model.decoder(latent)

            reconstructed_chunks.append(
                reconstructed[0, 0, :len(chunk)]
                .cpu()
                .numpy()
            )

    # Join chunks and crop to original length
    output = torch.cat(
        [
            torch.as_tensor(chunk)
            for chunk in reconstructed_chunks
        ]
    ).numpy()[:original_samples]

    # Save
    Path(args.output).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sf.write(
        args.output,
        output,
        config["sample_rate"]
    )

    print("Unquantized reconstruction saved:", args.output)
    print("Original samples:", original_samples)
    print("Reconstructed samples:", len(output))


if __name__ == "__main__":
    main()
