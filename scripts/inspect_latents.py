"""Inspect encoder latents and codebook usage of a trained neural codec.

Two modes:
  * Default: the validation speakers of the speaker-disjoint split (same
    split as train.py), using --val-crops evenly spaced crops per file.
  * --clip-ids: the whole of the named clips, cut into consecutive 1 s chunks
    exactly as the codec encodes them (the last chunk is zero padded).

For every quantizer stage it reports how many codebook entries are used, the
empirical entropy of the selected indices and the perplexity 2^H, plus the
entropy-bound rate compared with the fixed-length rate.

Examples:
    python scripts/inspect_latents.py --checkpoint checkpoints/best_q1.pt --clip-ids 1272-128104-0000
    python scripts/inspect_latents.py --checkpoint checkpoints/best.pt
"""
import sys
import json
import math
import random
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audiocodec.audio_io import load_audio
from audiocodec.models.neural.model import NeuralAudioCodec
from audiocodec.training.data import WavFolderDataset


def find_audio_files(folder):
    folder = Path(folder)
    return sorted(
        list(folder.rglob("*.flac")) +
        list(folder.rglob("*.wav"))
    )


def get_speaker(path):
    return path.parent.parent.name


def split_by_speaker(paths, validation_ratio=0.1, seed=42):
    speakers = sorted(set(get_speaker(p) for p in paths))

    rng = random.Random(seed)
    rng.shuffle(speakers)

    validation_count = max(
        1,
        round(len(speakers) * validation_ratio)
    )

    val_speakers = set(speakers[:validation_count])
    train_speakers = set(speakers[validation_count:])

    train_paths = [
        p for p in paths
        if get_speaker(p) in train_speakers
    ]

    val_paths = [
        p for p in paths
        if get_speaker(p) in val_speakers
    ]

    return train_paths, val_paths, train_speakers, val_speakers


def resolve_dataset_root(root):
    """Same dataset-root logic as train.py."""
    if (root / "LibriSpeech" / "dev-clean").exists():
        return root / "LibriSpeech" / "dev-clean"
    if (root / "dev-clean").exists():
        return root / "dev-clean"
    return root


def project_path(text):
    path = Path(text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def clip_batches(paths, sample_rate, segment_length, batch_size):
    """Whole clips as consecutive segments, zero padding the last one."""

    for path in paths:
        audio = load_audio(path, sample_rate)
        audio = torch.nn.functional.pad(
            audio, (0, (-audio.numel()) % segment_length)
        )

        chunks = audio.view(-1, 1, segment_length)

        for i in range(0, chunks.shape[0], batch_size):
            yield chunks[i:i + batch_size]


def entropy_bits(counts):
    """Empirical entropy, in bits, of a histogram of index counts."""

    total = counts.sum().item()

    if total == 0:
        return 0.0

    p = counts[counts > 0].double() / total

    return float(-(p * torch.log2(p)).sum().item())


def main():
    parser = argparse.ArgumentParser(
        description="Latent and codebook-usage statistics of a trained codec."
    )
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument(
        "--data-dir", default="data/training",
        help="Dataset folder (same default as train.py --train-dir)."
    )
    parser.add_argument(
        "--clip-ids", nargs="+", default=None,
        help="Use these whole clips (file name stems) instead of the "
             "validation speakers."
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--val-crops", type=int, default=4,
        help="Crops per file in validation-speaker mode."
    )
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = project_path(args.checkpoint)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    config = checkpoint.get("config")

    if config is None:
        with open(PROJECT_ROOT / "configs" / "base.json", "r") as f:
            config = json.load(f)

    model = NeuralAudioCodec(
        channels=tuple(config["channels"]),
        latent_dim=config["latent_dim"],
        num_quantizers=config["num_quantizers"],
        codebook_size=config["codebook_size"],
        vq_dim=config.get("vq_dim"),
        encoder_norm=config.get("encoder_norm", True)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    sample_rate = config["sample_rate"]
    segment_length = int(sample_rate * config["segment_seconds"])
    frames_per_second = sample_rate / (2 ** len(config["channels"]))

    dataset_root = resolve_dataset_root(project_path(args.data_dir))

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_root}"
        )

    all_paths = find_audio_files(dataset_root)

    if not all_paths:
        raise FileNotFoundError(
            f"No WAV or FLAC files found under: {dataset_root}"
        )

    if args.clip_ids:
        wanted = set(args.clip_ids)
        selected = [p for p in all_paths if p.stem in wanted]
        missing = wanted - {p.stem for p in selected}

        if missing:
            raise FileNotFoundError(
                f"Requested clip IDs not found: {sorted(missing)}"
            )

        batches = clip_batches(
            selected, sample_rate, segment_length, args.batch_size
        )
        mode_text = f"{len(selected)} whole clip(s)"
        speaker_lines = []
    else:
        _, val_paths, train_speakers, val_speakers = (
            split_by_speaker(all_paths)
        )

        val_dataset = WavFolderDataset(
            dataset_root,
            sample_rate=sample_rate,
            segment_seconds=config["segment_seconds"],
            paths=val_paths,
            random_crop=False,
            eval_crops=args.val_crops
        )

        batches = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda")
        )

        mode_text = f"{len(val_paths)} validation clips"
        speaker_lines = [
            f"Training speakers: {len(train_speakers)}",
            f"Validation speakers: {len(val_speakers)}",
        ]

    num_stages = config["num_quantizers"]
    codebook_size = config["codebook_size"]

    counts = [
        torch.zeros(codebook_size, dtype=torch.long)
        for _ in range(num_stages)
    ]

    residual_input_squares = [0.0] * num_stages
    residual_output_squares = [0.0] * num_stages
    residual_elements = [0] * num_stages

    encoder_squares = 0.0
    encoder_elements = 0

    codebook_loss_sum = 0.0
    commitment_loss_sum = 0.0
    batch_count = 0

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(
        f"Quantizer enabled in checkpoint: "
        f"{checkpoint.get('quantizer_enabled', 'unknown')}"
    )
    print(f"Device: {device}")
    print(f"Data: {mode_text} from {dataset_root}")

    for line in speaker_lines:
        print(line)

    if checkpoint.get("quantizer_enabled") is False:
        print(
            "\nWARNING: this checkpoint was trained without the quantizer, "
            "so its codebooks are untrained and the codebook statistics "
            "below are not meaningful."
        )

    with torch.no_grad():
        for batch in batches:
            batch = batch.to(device, non_blocking=True)

            z = model.encode_latent(batch)

            q, indices, cb_loss, commitment_loss = (
                model.quantizer(z)
            )

            # Encoder statistics
            encoder_squares += z.square().sum().item()
            encoder_elements += z.numel()

            # Reconstruct the residual progression using the
            # actual indices selected by the quantizer.
            residual = z.transpose(1, 2)

            for stage, embedding in enumerate(
                model.quantizer.codebooks
            ):
                stage_indices = indices[:, stage, :]

                counts[stage] += torch.bincount(
                    stage_indices.reshape(-1).cpu(),
                    minlength=codebook_size
                )

                residual_input_squares[stage] += (
                    residual.square().sum().item()
                )
                residual_elements[stage] += residual.numel()

                quantized_stage = embedding(stage_indices)

                residual = residual - quantized_stage

                residual_output_squares[stage] += (
                    residual.square().sum().item()
                )

            codebook_loss_sum += cb_loss.item()
            commitment_loss_sum += commitment_loss.item()
            batch_count += 1

    if batch_count == 0:
        raise RuntimeError("No audio batches were processed.")

    print("\nDataset statistics")
    print(
        f"Encoder RMS (quantizer input space): "
        f"{(encoder_squares / encoder_elements) ** 0.5:.6f}"
    )

    print("\nCodebook statistics")

    fixed_bits = math.ceil(math.log2(codebook_size))
    entropy_total_bits = 0.0

    for stage, embedding in enumerate(model.quantizer.codebooks):
        stage_counts = counts[stage]

        used = (stage_counts > 0).sum().item()
        unused = (stage_counts == 0).sum().item()
        total = stage_counts.sum().item()

        entropy = entropy_bits(stage_counts)
        entropy_total_bits += entropy

        most_used = stage_counts.max().item()

        input_rms = (
            residual_input_squares[stage] /
            residual_elements[stage]
        ) ** 0.5

        output_rms = (
            residual_output_squares[stage] /
            residual_elements[stage]
        ) ** 0.5

        weights = embedding.weight

        print(f"\nStage {stage + 1}")
        print(f"Total selections (frames): {total}")
        print(f"Used entries: {used}/{codebook_size}")
        print(f"Unused entries: {unused}")
        print(
            f"Most used entry: {most_used} selections "
            f"({100 * most_used / max(1, total):.1f}% of frames; "
            f"uniform would be {100 / codebook_size:.2f}%)"
        )
        print(
            f"Entropy of indices: {entropy:.3f} bits "
            f"(fixed code uses {fixed_bits}; "
            f"redundancy {fixed_bits - entropy:.3f} bits)"
        )
        print(
            f"Perplexity (2^H): {2 ** entropy:.1f} "
            f"effective entries of {codebook_size}"
        )
        print(f"Residual input RMS: {input_rms:.6f}")
        print(f"Residual output RMS: {output_rms:.6f}")
        print(f"Embedding mean: {weights.mean().item():.6f}")
        print(f"Embedding std: {weights.std().item():.6f}")
        print(
            f"Embedding RMS: "
            f"{weights.square().mean().sqrt().item():.6f}"
        )

    fixed_kbps = num_stages * fixed_bits * frames_per_second / 1000
    entropy_kbps = entropy_total_bits * frames_per_second / 1000

    print("\nRate summary (index payload only, no header)")
    print(f"Frames per second: {frames_per_second:g}")
    print(f"Fixed-length rate: {fixed_kbps:.3f} kbps")
    print(
        f"Zeroth-order entropy bound: {entropy_kbps:.3f} kbps "
        f"({100 * (1 - entropy_kbps / fixed_kbps):.1f}% below fixed)"
    )
    print(
        "The bound is an estimate for this data only: it ignores "
        "dependencies between frames and the cost of describing the code."
    )

    print("\nAverage quantizer losses")
    print(f"Codebook: {codebook_loss_sum / batch_count:.6f}")
    print(f"Commitment: {commitment_loss_sum / batch_count:.6f}")


if __name__ == "__main__":
    main()