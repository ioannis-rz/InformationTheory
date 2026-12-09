"""Measure the neural codec with and without the quantizer.

The unquantized path feeds the raw encoder latent to the decoder. It is the
quality ceiling of the encoder/decoder pair, so the gap to the quantized
codec is the loss caused by quantization alone. There is no bitstream for
the unquantized path, so its rate is left empty.

Results are printed to the terminal: one line per clip while it runs, then
a mean/median summary table. Decoded WAVs are written to --output-dir/audio
only with --save-audio.

Example:
    python scripts/test_unquantized.py --save-audio
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audiocodec.audio_io import load_audio
from audiocodec.evaluation.batch import (
    find_clips,
    safe_name,
    print_table,
    summarize,
)
from audiocodec.evaluation.metrics import compute_metrics
from audiocodec.evaluation.runner import evaluate_codec
from audiocodec.models.neural.codec import NeuralCodec, load_neural_model

UNQUANTIZED = "Neural (unquantized)"
QUANTIZED = "Neural (quantized)"
FAMILY = "Neural (yours)"


@torch.inference_mode()
def reconstruct_unquantized(model, cfg, device, audio):
    """Encoder -> decoder with no quantizer, one segment at a time."""

    chunk = int(cfg["sample_rate"] * cfg["segment_seconds"])
    n = len(audio)

    x = torch.from_numpy(audio)
    x = torch.nn.functional.pad(x, (0, (-n) % chunk))

    outs = []

    for start in range(0, len(x), chunk):
        segment = x[start:start + chunk][None, None].to(device)
        outs.append(
            model.decode_latent(model.encode_latent(segment))[0, 0].cpu().numpy()
        )

    return np.concatenate(outs)[:n]


def main():
    parser = argparse.ArgumentParser(
        description="Neural codec with and without quantization."
    )
    parser.add_argument("--input-dir", default="data/compare")
    parser.add_argument("--output-dir", default="results/unquantized",
                        help="Only used by --save-audio.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"],
                        default="auto")
    parser.add_argument("--lsd-floor-db", type=float, default=None)
    parser.add_argument("--no-perceptual", action="store_true")
    parser.add_argument("--save-audio", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    clips = find_clips(input_dir)

    if not clips:
        raise SystemExit(f"No WAV/FLAC clips found under {input_dir}")

    if not Path(args.checkpoint).exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model, cfg = load_neural_model(args.checkpoint, device)
    sr = cfg["sample_rate"]

    quantized_codec = NeuralCodec(args.checkpoint, device=device_name)
    quantized_codec.warmup()

    output_dir = Path(args.output_dir)
    perceptual = not args.no_perceptual

    print(f"{len(clips)} clips | {sr} Hz mono | device {device}", flush=True)

    rows = []

    for clip in clips:
        name = clip.relative_to(input_dir).with_suffix("")

        try:
            reference = load_audio(clip, sr).numpy()

            # Quantized: the real codec, real bitstream.
            q_row, q_audio = evaluate_codec(
                quantized_codec, reference, sr,
                lsd_floor_db=args.lsd_floor_db, perceptual=perceptual,
            )
            q_row["Codec"] = QUANTIZED
            rows.append({"Clip": str(name), **q_row, "Status": "ok"})

            # Unquantized: encoder + decoder only.
            u_audio = reconstruct_unquantized(model, cfg, device, reference)
            u_metrics, _ = compute_metrics(
                reference, u_audio, sr,
                lsd_floor_db=args.lsd_floor_db, perceptual=perceptual,
            )
            rows.append({
                "Clip": str(name),
                "Codec": UNQUANTIZED,
                "Family": FAMILY,
                "Rate kind": "n/a (no bitstream)",
                **u_metrics,
                "Status": "ok",
            })

            if args.save_audio:
                for label, audio in ((QUANTIZED, q_audio),
                                     (UNQUANTIZED, u_audio)):
                    out = (output_dir / "audio" / safe_name(label)
                           / name.with_suffix(".wav"))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out), audio[:len(reference)], sr)

            print(
                f"  {name} | SNR unquantized {u_metrics['SNR (dB)']:.2f} dB"
                f" vs quantized {q_row['SNR (dB)']:.2f} dB"
                f" | LSD {u_metrics['LSD (dB)']:.2f} vs"
                f" {q_row['LSD (dB)']:.2f} dB",
                flush=True,
            )

        except Exception as exc:
            rows.append({"Clip": str(name), "Codec": "Neural",
                         "Status": f"error: {exc}"})
            print(f"  {name} | ERROR: {exc}", flush=True)

    summary = summarize(rows)

    columns = [
        ("Codec", "Codec", ""),
        ("Stat", "Statistic", ""),
        ("Clips", "Clips", ".0f"),
        ("kbps", "Rate (kbps)", ".2f"),
        ("SNR dB", "SNR (dB)", ".2f"),
        ("LSD dB", "LSD (dB)", ".2f"),
    ]

    for header, key in (("STOI", "STOI"), ("PESQ", "PESQ (wb)")):
        if any(key in row for row in summary):
            columns.append((header, key, ".3f"))

    print("\nSummary")
    print_table(summary, columns)

    failures = [r for r in rows if r.get("Status") != "ok"]

    if failures:
        print(f"\n{len(failures)} failed (see ERROR lines above).")


if __name__ == "__main__":
    main()