from pathlib import Path
import argparse
import sys

import torch
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from pystoi import stoi
from pesq import pesq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audiocodec.models.neural.model import NeuralAudioCodec
from audiocodec.audio_io import load_audio


def stats(name, x):
    x = x.detach().float()
    print(
        f"{name:24s} shape={tuple(x.shape)} "
        f"mean={x.mean().item(): .6f} std={x.std().item(): .6f} "
        f"rms={x.square().mean().sqrt().item(): .6f} "
        f"min={x.min().item(): .6f} max={x.max().item(): .6f}"
    )


def snr_db(reference, estimate):
    n = min(reference.numel(), estimate.numel())
    reference, estimate = reference[:n], estimate[:n]

    noise = (reference - estimate).square().mean().item() + 1e-12
    signal = reference.square().mean().item() + 1e-12

    return 10 * np.log10(signal / noise)


def speech_metrics(reference, estimate, sr):
    """
    Compute speech intelligibility and perceptual quality metrics.

    reference and estimate are 1D NumPy arrays.
    """
    n = min(reference.size, estimate.size)

    reference = reference[:n].astype(np.float32)
    estimate = estimate[:n].astype(np.float32)

    results = {}

    try:
        results["STOI"] = stoi(
            reference,
            estimate,
            sr,
            extended=False
        )
    except Exception as exc:
        results["STOI"] = f"Unavailable ({exc})"

    try:
        if sr == 16000:
            mode = "wb"
        elif sr == 8000:
            mode = "nb"
        else:
            raise ValueError(
                "PESQ supports 8000 Hz (nb) or 16000 Hz (wb)."
            )

        results["PESQ"] = pesq(
            sr,
            reference,
            estimate,
            mode
        )
    except Exception as exc:
        results["PESQ"] = f"Unavailable ({exc})"

    return results


def save_spec(path, original, direct, quantized, sr):
    items = [
        ("Original", original),
        ("Direct encoder-decoder", direct),
        ("Quantized reconstruction", quantized),
    ]

    fig, axes = plt.subplots(
        len(items),
        1,
        figsize=(12, 8),
        constrained_layout=True
    )

    for ax, (title, audio) in zip(axes, items):
        ax.specgram(
            audio.squeeze().cpu().numpy(),
            NFFT=512,
            Fs=sr,
            noverlap=384
        )
        ax.set_title(title)
        ax.set_ylim(0, 8000)

    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect encoder/decoder and quantizer behavior with an existing checkpoint."
    )

    parser.add_argument(
        "audio",
        nargs="+",
        help="One or more WAV/FLAC files to inspect"
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best.pt"
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000
    )

    parser.add_argument(
        "--out-dir",
        default="diagnostics"
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the whole utterance instead of a --seconds crop from the middle."
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = PROJECT_ROOT / args.checkpoint
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    cfg = checkpoint.get("config", {})

    model = NeuralAudioCodec(
        channels=tuple(cfg.get("channels", (64, 128, 256, 256))),
        latent_dim=cfg.get("latent_dim", 256),
        num_quantizers=cfg.get("num_quantizers", 2),
        codebook_size=cfg.get("codebook_size", 128),
        vq_dim=cfg.get("vq_dim"),
        encoder_norm=cfg.get("encoder_norm", True),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(
        f"Quantizer enabled in checkpoint: "
        f"{checkpoint.get('quantizer_enabled', 'unknown')}"
    )
    print(f"Device: {device}")
    print("This script does not train or modify the model.\n")

    length = int(args.sample_rate * args.seconds)

    with torch.no_grad():
        for audio_path in args.audio:
            path = Path(audio_path)

            audio = load_audio(
                path,
                args.sample_rate
            ).float()

            if args.full:
                factor = 2 ** len(cfg.get("channels", (64, 128, 256, 256)))
                target = audio.numel() + (-audio.numel()) % factor
            else:
                target = length

            if audio.numel() < target:
                audio = torch.nn.functional.pad(
                    audio,
                    (0, target - audio.numel())
                )
            elif audio.numel() > target:
                start = (audio.numel() - target) // 2
                audio = audio[start:start + target]

            x = audio.unsqueeze(0).unsqueeze(0).to(device)

            z = model.encode_latent(x)

            direct = model.decode_latent(z)[..., :x.shape[-1]]

            q, indices, cb_loss, commitment_loss = (
                model.quantizer(z)
            )

            quantized = model.decode_latent(q)[..., :x.shape[-1]]

            print(f"\n--- {path.name} ---")

            stats("Input waveform", x)
            stats("Encoder latent", z)
            stats("Quantized latent", q)
            stats("Latent residual (z-q)", z - q)
            stats("Direct decoder output", direct)
            stats("Quantized decoder output", quantized)

            direct_snr = snr_db(x, direct)
            quantized_snr = snr_db(x, quantized)

            print(f"\nDirect reconstruction SNR: {direct_snr:.2f} dB")
            print(f"Quantized reconstruction SNR: {quantized_snr:.2f} dB")

            print(
                f"Latent quantization relative error: "
                f"{(z - q).norm() / (z.norm() + 1e-12):.4f}"
            )

            print(
                f"Codebook loss: {cb_loss.item():.6f} | "
                f"Commitment: {commitment_loss.item():.6f}"
            )

            # Convert to 1D NumPy arrays for STOI and PESQ.
            reference_np = x.squeeze().cpu().numpy()
            direct_np = direct.squeeze().cpu().numpy()
            quantized_np = quantized.squeeze().cpu().numpy()

            direct_metrics = speech_metrics(
                reference_np,
                direct_np,
                args.sample_rate
            )

            quantized_metrics = speech_metrics(
                reference_np,
                quantized_np,
                args.sample_rate
            )

            print("\nSpeech quality metrics:")

            print("  Direct reconstruction:")
            print(f"    STOI: {direct_metrics['STOI']}")
            print(f"    PESQ: {direct_metrics['PESQ']}")

            print("  Quantized reconstruction:")
            print(f"    STOI: {quantized_metrics['STOI']}")
            print(f"    PESQ: {quantized_metrics['PESQ']}")

            stem = path.stem

            sf.write(
                out_dir / f"{stem}_original.wav",
                reference_np,
                args.sample_rate
            )

            sf.write(
                out_dir / f"{stem}_direct.wav",
                direct_np,
                args.sample_rate
            )

            sf.write(
                out_dir / f"{stem}_quantized.wav",
                quantized_np,
                args.sample_rate
            )

            save_spec(
                out_dir / f"{stem}_spectrograms.png",
                x,
                direct,
                quantized,
                args.sample_rate
            )

            print(f"Saved WAVs and spectrogram to: {out_dir}")

    print(
        "\nCompare direct and quantized STOI/PESQ scores to see whether "
        "quantization affects speech intelligibility or perceptual quality."
    )


if __name__ == "__main__":
    main()