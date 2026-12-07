
import sys
import json
import random
import time
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from codec.audio_data import WavFolderDataset
from codec.model import NeuralAudioCodec
from codec.losses import codec_loss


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

    validation_count = max(1, round(len(speakers) * validation_ratio))
    val_speakers = set(speakers[:validation_count])
    train_speakers = set(speakers[validation_count:])

    train_paths = [
        p for p in paths if get_speaker(p) in train_speakers
    ]

    val_paths = [
        p for p in paths if get_speaker(p) in val_speakers
    ]

    return train_paths, val_paths, train_speakers, val_speakers


def format_time(seconds):
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours:
        return f"{hours}h {minutes}m {secs}s"

    if minutes:
        return f"{minutes}m {secs}s"

    return f"{secs}s"


def initialize_codebooks(model, train_loader, device):
    """
    Initialize the residual codebooks using encoder outputs
    from several training batches.
    """

    model.eval()

    latent_batches = []
    initialization_batches = 8

    print("\nInitializing codebooks with k-means...", flush=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(train_loader):
            batch = batch.to(device, non_blocking=True)

            latents = model.encoder(batch)
            latent_batches.append(latents)

            if batch_idx + 1 >= initialization_batches:
                break

    if not latent_batches:
        raise RuntimeError(
            "Could not collect audio batches for codebook initialization."
        )

    print(
        f"Collected latent vectors from {len(latent_batches)} batches.",
        flush=True
    )

    model.quantizer.initialize_codebooks(
        latent_batches,
        kmeans_iterations=15,
        max_samples=10000
    )

    del latent_batches

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Codebook initialization complete.\n", flush=True)

    model.train()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-dir",
        default="data/LibriSpeech/dev-clean"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=25
    )

    args = parser.parse_args()

    config_path = PROJECT_ROOT / "configs" / "base.json"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dataset_root = Path(args.train_dir)

    # Accept either data/ or the direct dev-clean directory.
    if (dataset_root / "LibriSpeech" / "dev-clean").exists():
        dataset_root = dataset_root / "LibriSpeech" / "dev-clean"
    elif (dataset_root / "dev-clean").exists():
        dataset_root = dataset_root / "dev-clean"

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_root}"
        )

    all_paths = find_audio_files(dataset_root)

    if not all_paths:
        raise FileNotFoundError(
            f"No WAV or FLAC files found under: {dataset_root}"
        )

    train_paths, val_paths, train_speakers, val_speakers = (
        split_by_speaker(all_paths)
    )

    if not train_paths or not val_paths:
        raise ValueError(
            "The training or validation split is empty. "
            "Check the dataset structure and speaker split."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}", flush=True)
    print(f"Training speakers: {len(train_speakers)}", flush=True)
    print(f"Validation speakers: {len(val_speakers)}", flush=True)
    print(f"Training clips: {len(train_paths)}", flush=True)
    print(f"Validation clips: {len(val_paths)}", flush=True)

    sample_rate = cfg["sample_rate"]

    segment_seconds = (
        args.segment_seconds
        if args.segment_seconds is not None
        else cfg["segment_seconds"]
    )

    train_ds = WavFolderDataset(
        dataset_root,
        sample_rate=sample_rate,
        segment_seconds=segment_seconds,
        paths=train_paths
    )

    val_ds = WavFolderDataset(
        dataset_root,
        sample_rate=sample_rate,
        segment_seconds=segment_seconds,
        paths=val_paths,
        random_crop=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    # Create a completely new model.
    model = NeuralAudioCodec(
        channels=cfg["channels"],
        latent_dim=cfg["latent_dim"],
        num_quantizers=cfg["num_quantizers"],
        codebook_size=cfg["codebook_size"]
    ).to(device)

    # Initialize codebooks before training.
    initialize_codebooks(model, train_loader, device)

    # Create optimizer after initialization.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["learning_rate"]
    )

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    total_start = time.perf_counter()
    completed_epoch_times = []

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()

        component_sums = {
            "waveform": 0.0,
            "spectral_convergence": 0.0,
            "log_magnitude": 0.0,
            "codebook": 0.0,
            "commitment": 0.0
        }

        # -------------------------
        # Training
        # -------------------------

        model.train()

        train_loss_sum = 0.0
        train_batches = 0

        print(
            f"\nEpoch {epoch}/{args.epochs} started",
            flush=True
        )

        for batch_idx, batch in enumerate(train_loader, start=1):
            batch = batch.to(device, non_blocking=True)

            optimizer.zero_grad()

            reconstructed, indices, codebook_loss, commitment_loss = (
                model(batch)
            )

            loss, loss_parts = codec_loss(
                reconstructed,
                batch,
                codebook_loss,
                commitment_loss,
                waveform_weight=cfg["waveform_loss_weight"],
                stft_weight=cfg["stft_loss_weight"],
                commitment_weight=cfg["commitment_weight"]
            )

            for name, value in loss_parts.items():
                component_sums[name] += value.item()

            if batch_idx == 1:
                print(
                    f"Loss components | "
                    f"Wave: {loss_parts['waveform'].item():.4f} | "
                    f"Spectral convergence: "
                    f"{loss_parts['spectral_convergence'].item():.4f} | "
                    f"Log magnitude: "
                    f"{loss_parts['log_magnitude'].item():.4f} | "
                    f"Codebook: {loss_parts['codebook'].item():.4f} | "
                    f"Commitment: {loss_parts['commitment'].item():.4f}",
                    flush=True
                )

            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

            if (
                batch_idx % args.progress_every == 0
                or batch_idx == len(train_loader)
            ):
                if device.type == "cuda":
                    torch.cuda.synchronize()

                elapsed = time.perf_counter() - epoch_start

                avg_batch_time = elapsed / batch_idx
                remaining_batches = len(train_loader) - batch_idx
                train_eta = avg_batch_time * remaining_batches

                epoch_progress = 100 * batch_idx / len(train_loader)

                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"Train {batch_idx}/{len(train_loader)} "
                    f"({epoch_progress:.1f}%) | "
                    f"Loss {loss.item():.5f} | "
                    f"Elapsed {format_time(elapsed)} | "
                    f"Train ETA {format_time(train_eta)}",
                    flush=True
                )

        avg_train_loss = train_loss_sum / max(1, train_batches)

        print("Average training loss components:", flush=True)

        for name, value in component_sums.items():
            print(
                f"  {name}: {value / max(1, train_batches):.6f}",
                flush=True
            )

        # -------------------------
        # Validation
        # -------------------------

        model.eval()

        val_loss_sum = 0.0
        val_batches = 0

        val_start = time.perf_counter()

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader, start=1):
                batch = batch.to(device, non_blocking=True)

                reconstructed, indices, codebook_loss, commitment_loss = (
                    model(batch)
                )

                loss, _ = codec_loss(
                    reconstructed,
                    batch,
                    codebook_loss,
                    commitment_loss,
                    waveform_weight=cfg["waveform_loss_weight"],
                    stft_weight=cfg["stft_loss_weight"],
                    commitment_weight=cfg["commitment_weight"]
                )

                val_loss_sum += loss.item()
                val_batches += 1

                if (
                    batch_idx % args.progress_every == 0
                    or batch_idx == len(val_loader)
                ):
                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    elapsed = time.perf_counter() - val_start
                    avg_batch_time = elapsed / batch_idx
                    remaining_batches = len(val_loader) - batch_idx
                    val_eta = avg_batch_time * remaining_batches

                    print(
                        f"Epoch {epoch}/{args.epochs} | "
                        f"Validation {batch_idx}/{len(val_loader)} | "
                        f"ETA {format_time(val_eta)}",
                        flush=True
                    )

        avg_val_loss = val_loss_sum / max(1, val_batches)

        epoch_elapsed = time.perf_counter() - epoch_start
        completed_epoch_times.append(epoch_elapsed)

        avg_epoch_time = sum(completed_epoch_times) / len(
            completed_epoch_times
        )

        remaining_epochs = args.epochs - epoch
        total_eta = avg_epoch_time * remaining_epochs

        print(
            f"\nEpoch {epoch}/{args.epochs} complete | "
            f"Train Loss: {avg_train_loss:.6f} | "
            f"Val Loss: {avg_val_loss:.6f} | "
            f"Duration: {format_time(epoch_elapsed)}",
            flush=True
        )

        print(
            f"Overall elapsed: "
            f"{format_time(time.perf_counter() - total_start)} | "
            f"Estimated remaining: {format_time(total_eta)}",
            flush=True
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "config": cfg
        }

        torch.save(
            checkpoint,
            checkpoint_dir / "latest.pt"
        )

        print("Saved latest checkpoint.", flush=True)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

            torch.save(
                checkpoint,
                checkpoint_dir / "best.pt"
            )

            print("Saved new best checkpoint.", flush=True)

    print("\nTraining complete.", flush=True)

    print(
        f"Best validation loss: {best_val_loss:.6f}",
        flush=True
    )

    print(
        f"Total training time: "
        f"{format_time(time.perf_counter() - total_start)}",
        flush=True
    )

    print(
        f"Checkpoints saved in: {checkpoint_dir}",
        flush=True
    )


if __name__ == "__main__":
    main()
