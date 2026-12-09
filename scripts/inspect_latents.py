
import sys
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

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


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with open(PROJECT_ROOT / "configs" / "base.json", "r") as f:
        config = json.load(f)

    dataset_root = resolve_dataset_root(PROJECT_ROOT / "data" / "training") 

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_root}"
        )

    checkpoint_path = PROJECT_ROOT / "checkpoints" / "best.pt"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = NeuralAudioCodec(
        channels=tuple(config["channels"]),
        latent_dim=config["latent_dim"],
        num_quantizers=config["num_quantizers"],
        codebook_size=config["codebook_size"],
        vq_dim=checkpoint.get("config", config).get("vq_dim"),
        encoder_norm=checkpoint.get("config", config).get("encoder_norm", True)
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )    
    model.eval()

    all_paths = find_audio_files(dataset_root)

    _, val_paths, train_speakers, val_speakers = (
        split_by_speaker(all_paths)
    )

    val_dataset = WavFolderDataset(
        dataset_root,
        sample_rate=config["sample_rate"],
        segment_seconds=config["segment_seconds"],
        paths=val_paths,
        random_crop=False,
        eval_crops=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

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
    print(f"Device: {device}")
    print(f"Training speakers: {len(train_speakers)}")
    print(f"Validation speakers: {len(val_speakers)}")
    print(f"Validation clips: {len(val_paths)}")

    with torch.no_grad():
        for batch in val_loader:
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

    print("\nDataset statistics")
    print(
        f"Encoder RMS: "
        f"{(encoder_squares / encoder_elements) ** 0.5:.6f}"
    )

    print("\nCodebook statistics")

    for stage, embedding in enumerate(model.quantizer.codebooks):
        stage_counts = counts[stage]

        used = (stage_counts > 0).sum().item()
        unused = (stage_counts == 0).sum().item()
        total = stage_counts.sum().item()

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
        print(f"Total selections: {total}")
        print(f"Used entries: {used}/{codebook_size}")
        print(f"Unused entries: {unused}")
        print(
            f"Most used entry: "
            f"{stage_counts.max().item()} selections"
        )
        print(f"Residual input RMS: {input_rms:.6f}")
        print(f"Residual output RMS: {output_rms:.6f}")
        print(f"Embedding mean: {weights.mean().item():.6f}")
        print(f"Embedding std: {weights.std().item():.6f}")
        print(
            f"Embedding RMS: "
            f"{weights.square().mean().sqrt().item():.6f}"
        )

    print("\nAverage quantizer losses")
    print(f"Codebook: {codebook_loss_sum / batch_count:.6f}")
    print(f"Commitment: {commitment_loss_sum / batch_count:.6f}")


if __name__ == "__main__":
    main()
