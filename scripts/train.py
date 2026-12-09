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

from audiocodec.training.data import WavFolderDataset
from audiocodec.models.neural.model import NeuralAudioCodec
from audiocodec.training.losses import codec_loss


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
    Initialize the residual codebooks with k-means on encoder outputs
    from several training batches. Called after the warmup, once the
    encoder produces meaningful latents.
    """

    model.eval()

    latent_batches = []
    initialization_batches = 8

    print("\nInitializing codebooks with k-means...", flush=True)

    with torch.no_grad():
        for batch_idx, batch in enumerate(train_loader):
            batch = batch.to(device, non_blocking=True)

            latents = model.encode_latent(batch)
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
        max_samples=50000
    )

    del latent_batches

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Codebook initialization complete.\n", flush=True)

    model.train()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-dir", default="data/training")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--segment-seconds", type=float, default=None)

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Defaults to batch_size in configs/base.json."
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=8,
        help="Random crops per file per epoch (more steps per epoch)."
    )

    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1000,
        help="Steps trained without the quantizer before k-means init."
    )

    parser.add_argument(
        "--overfit-clips",
        type=int,
        default=0,
        help="If > 0, train and validate on only this many sorted clips."
    )

    parser.add_argument(
        "--clip-ids",
        nargs="+",
        default=None,
        help="Exact audio filename stems to use, e.g. 1272-128104-0000 1272-128104-0001."
    )

    parser.add_argument(
        "--disable-quantizer",
        action="store_true",
        help="Keep quantization off for the entire run; save best.pt for the unquantized model."
    )

    parser.add_argument(
        "--tag",
        default=None,
        help="Suffix for checkpoint files: best_<tag>.pt, latest_<tag>.pt. "
             "Defaults to 'unquantized' with --disable-quantizer."
    )

    parser.add_argument(
        "--val-crops",
        type=int,
        default=4,
        help="Evenly spaced validation crops per file (not just the first segment)."
    )

    parser.add_argument("--progress-every", type=int, default=25)

    args = parser.parse_args()

    tag = args.tag or ("unquantized" if args.disable_quantizer else "")
    suffix = f"_{tag}" if tag else ""

    config_path = PROJECT_ROOT / "configs" / "base.json"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else cfg["batch_size"]
    )

    dataset_root = Path(args.train_dir)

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

    if args.clip_ids:
        wanted = set(args.clip_ids)
        train_paths = [p for p in all_paths if p.stem in wanted]
        missing = wanted - {p.stem for p in train_paths}
        if missing:
            raise FileNotFoundError(f"Requested clip IDs not found: {sorted(missing)}")
        if len(train_paths) != len(wanted):
            raise ValueError("Clip IDs must uniquely identify files.")
        val_paths = train_paths
        train_speakers = {get_speaker(p) for p in train_paths}
        val_speakers = train_speakers
        print(
            f"OVERFIT TEST: using exactly {len(train_paths)} requested clips "
            "for both training and validation.",
            flush=True
        )
        for path in train_paths:
            print(f"  {path}")
    elif args.overfit_clips > 0:
        # Same clips for training and validation: a pure overfit test.
        train_paths = all_paths[:args.overfit_clips]
        val_paths = train_paths
        train_speakers = {get_speaker(p) for p in train_paths}
        val_speakers = train_speakers
        print(
            f"OVERFIT TEST: using {len(train_paths)} clips "
            f"for both training and validation.",
            flush=True
        )
        for path in train_paths:
            print(f"  {path}")
    else:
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
        paths=train_paths,
        repeats=args.repeats
    )

    val_ds = WavFolderDataset(
        dataset_root,
        sample_rate=sample_rate,
        segment_seconds=segment_seconds,
        paths=val_paths,
        random_crop=False,
        eval_crops=args.val_crops
    )

    # Audio is cached in RAM, so worker processes are not needed
    # (and would copy the cache on Windows).
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs

    print(f"Batch size: {batch_size}", flush=True)
    print(
        f"Steps per epoch: {steps_per_epoch} | "
        f"Total steps: {total_steps} | "
        f"Warmup steps: {args.warmup_steps}",
        flush=True
    )

    if args.disable_quantizer:
        print("UNQUANTIZED EXPERIMENT: quantizer disabled for the entire run.", flush=True)
    elif total_steps <= args.warmup_steps:
        print(
            "WARNING: total steps <= warmup steps; the quantizer "
            "will never be enabled.",
            flush=True
        )

    model = NeuralAudioCodec(
        channels=tuple(cfg["channels"]),
        latent_dim=cfg["latent_dim"],
        num_quantizers=cfg["num_quantizers"],
        codebook_size=cfg["codebook_size"],
        vq_dim=cfg.get("vq_dim"),
        encoder_norm=cfg.get("encoder_norm", True)
    ).to(device)

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"]
    )

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Remember which speakers/files were held out, for export_heldout.py.
    with open(checkpoint_dir / f"split{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_root": str(dataset_root),
                "val_speakers": sorted(val_speakers),
                "val_paths": [str(p) for p in val_paths],
            },
            f,
            indent=2
        )

    best_val_loss = float("inf")
    total_start = time.perf_counter()
    completed_epoch_times = []

    global_step = 0
    codebooks_initialized = args.warmup_steps <= 0

    if codebooks_initialized:
        initialize_codebooks(model, train_loader, device)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()

        # Keep scalar sums on the training device. Converting each batch's
        # losses to Python floats with .item() forces a CUDA synchronization.
        component_sums = {
            "waveform": torch.zeros((), device=device),
            "spectral_convergence": torch.zeros((), device=device),
            "log_magnitude": torch.zeros((), device=device),
            "codebook": torch.zeros((), device=device),
            "commitment": torch.zeros((), device=device),
            "mel": torch.zeros((), device=device)
        }

        # -------------------------
        # Training
        # -------------------------

        model.train()

        train_loss_sum = torch.zeros((), device=device)
        train_batches = 0

        print(f"\nEpoch {epoch}/{args.epochs} started", flush=True)

        for batch_idx, batch in enumerate(train_loader, start=1):
            batch = batch.to(device, non_blocking=True)

            # Run k-means once, when the warmup ends.
            if (
                not args.disable_quantizer
                and not codebooks_initialized
                and global_step >= args.warmup_steps
            ):
                initialize_codebooks(model, train_loader, device)
                codebooks_initialized = True
                best_val_loss = float("inf")  # losses are not comparable

            quantize = codebooks_initialized and not args.disable_quantizer

            optimizer.zero_grad()

            reconstructed, indices, codebook_loss, commitment_loss = (
                model(batch, quantize=quantize)
            )

            loss, loss_parts = codec_loss(
                reconstructed,
                batch,
                codebook_loss,
                commitment_loss,
                waveform_weight=cfg["waveform_loss_weight"],
                stft_weight=cfg["stft_loss_weight"],
                commitment_weight=cfg["commitment_weight"],
                mel_weight=cfg.get("mel_loss_weight", 0.0),
                sample_rate=sample_rate
            )

            for name, value in loss_parts.items():
                component_sums[name].add_(value.detach())

            if batch_idx == 1:
                # This is an intentional one-time sync per epoch for the
                # initial component diagnostic, not every training batch.
                print(
                    f"Quantizer: {'ON' if quantize else 'OFF (warmup)'} | "
                    f"Wave: {loss_parts['waveform'].item():.4f} | "
                    f"SC: {loss_parts['spectral_convergence'].item():.4f} | "
                    f"LogMag: {loss_parts['log_magnitude'].item():.4f} | "
                    f"Commitment: {loss_parts['commitment'].item():.4f} | "
                    f"Mel: {loss_parts['mel'].item():.4f}",
                    flush=True
                )

            loss.backward()
            optimizer.step()

            global_step += 1

            train_loss_sum.add_(loss.detach())
            train_batches += 1

            if (
                batch_idx % args.progress_every == 0
                or batch_idx == len(train_loader)
            ):
                # Reading the loss for a progress report synchronizes CUDA
                # here, at the configured reporting interval only.
                last_loss = loss.detach().item()

                elapsed = time.perf_counter() - epoch_start

                avg_batch_time = elapsed / batch_idx
                remaining_batches = len(train_loader) - batch_idx
                train_eta = avg_batch_time * remaining_batches

                epoch_progress = 100 * batch_idx / len(train_loader)

                print(
                    f"Epoch {epoch}/{args.epochs} | "
                    f"Step {global_step}/{total_steps} | "
                    f"Train {batch_idx}/{len(train_loader)} "
                    f"({epoch_progress:.1f}%) | "
                    f"Loss {last_loss:.5f} | "
                    f"Elapsed {format_time(elapsed)} | "
                    f"Train ETA {format_time(train_eta)}",
                    flush=True
                )

        # Convert accumulated device scalars to host values only once
        # after the training loop has finished.
        avg_train_loss = train_loss_sum.item() / max(1, train_batches)

        print("Average training loss components:", flush=True)

        for name, value in component_sums.items():
            print(
                f"  {name}: {value.item() / max(1, train_batches):.6f}",
                flush=True
            )

        # -------------------------
        # Validation
        # -------------------------

        model.eval()

        val_loss_sum = torch.zeros((), device=device)
        val_batches = 0
        val_start = time.perf_counter()

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader, start=1):
                batch = batch.to(device, non_blocking=True)

                reconstructed, indices, codebook_loss, commitment_loss = (
                    model(batch, quantize=(codebooks_initialized and not args.disable_quantizer))
                )

                loss, _ = codec_loss(
                    reconstructed,
                    batch,
                    codebook_loss,
                    commitment_loss,
                    waveform_weight=cfg["waveform_loss_weight"],
                    stft_weight=cfg["stft_loss_weight"],
                    commitment_weight=cfg["commitment_weight"],
                    mel_weight=cfg.get("mel_loss_weight", 0.0),
                    sample_rate=sample_rate
                )

                val_loss_sum.add_(loss.detach())
                val_batches += 1

                if (
                    batch_idx % args.progress_every == 0
                    or batch_idx == len(val_loader)
                ):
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

        avg_val_loss = val_loss_sum.item() / max(1, val_batches)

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
            f"Quantizer: {'ON' if codebooks_initialized else 'OFF'} | "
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
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "quantizer_enabled": codebooks_initialized,
            "config": cfg
        }


        latest_path = checkpoint_dir / f"latest{suffix}.pt"
        temp_path = checkpoint_dir / f"latest{suffix}.tmp"

        torch.save(checkpoint, temp_path)
        temp_path.replace(latest_path)
        # torch.save(checkpoint, checkpoint_dir / "latest.pt")
        print("Saved latest checkpoint.", flush=True)

        # In this experiment, an unquantized checkpoint is intentionally valid.
        checkpoint_is_valid = args.disable_quantizer or codebooks_initialized
        if checkpoint_is_valid and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

            torch.save(checkpoint, checkpoint_dir / f"best{suffix}.pt")
            print("Saved new best checkpoint.", flush=True)

    print("\nTraining complete.", flush=True)
    print(
        f"Best validation loss: {best_val_loss:.6f}"
        if best_val_loss < float("inf")
        else "Best validation loss: not recorded",
        flush=True
    )
    print(
        f"Total training time: "
        f"{format_time(time.perf_counter() - total_start)}",
        flush=True
    )
    print(f"Checkpoints saved in: {checkpoint_dir}", flush=True)


if __name__ == "__main__":
    main()
