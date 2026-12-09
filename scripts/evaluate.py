"""Evaluate DPCM, MP3, Opus, EnCodec and the neural codec on a folder of clips.

Uses the same Codec classes and evaluate_codec() as the Streamlit app, so
rates, delay alignment and metrics match it exactly.

Results are printed to the terminal: one line per clip and codec while it
runs, then a mean/median summary table per codec. Decoded WAVs are written
to --output-dir/audio only with --save-audio.

Example:
    python scripts/evaluate.py --codecs neural mp3 --save-audio
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from audiocodec.audio_io import load_audio
from audiocodec.evaluation.batch import (
    find_clips,
    safe_name,
    print_table,
    summarize,
)
from audiocodec.evaluation.runner import evaluate_codec
from audiocodec.models.dpcm import DpcmCodec
from audiocodec.models.encodec import EncodecCodec
from audiocodec.models.mp3 import Mp3Codec
from audiocodec.models.neural.codec import NeuralCodec
from audiocodec.models.opus import OpusCodec


def build_codecs(args):
    """Return a list of (label, factory). Factories are called lazily so a
    missing dependency only fails that codec, not the whole run."""

    device = None if args.device == "auto" else args.device
    specs = []

    if "neural" in args.codecs:
        specs.append((
            "Your Neural Codec",
            lambda: NeuralCodec(args.checkpoint, device=device),
        ))

    if "dpcm" in args.codecs:
        specs.append((
            f"DPCM ({args.dpcm_entropy}, target {args.dpcm_bitrate:g} kbps)",
            lambda: DpcmCodec(args.dpcm_bitrate, args.dpcm_entropy),
        ))

    if "mp3" in args.codecs:
        for bitrate in args.mp3_bitrates:
            specs.append((
                f"MP3 ({bitrate}k)",
                lambda b=bitrate: Mp3Codec(b),
            ))

    if "opus" in args.codecs:
        for bitrate in args.opus_bitrates:
            specs.append((
                f"Opus ({bitrate}k)",
                lambda b=bitrate: OpusCodec(b),
            ))

    if "encodec" in args.codecs:
        for bandwidth in args.encodec_bandwidths:
            specs.append((
                f"EnCodec ({bandwidth:g} kbps)",
                lambda w=bandwidth: EncodecCodec(w, device=device),
            ))

    return specs


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate codecs on a folder of audio clips."
    )
    parser.add_argument("--input-dir", default="data/compare",
                        help="Folder of WAV/FLAC clips.")
    parser.add_argument("--output-dir", default="results/comparison",
                        help="Only used by --save-audio.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--codecs", nargs="+",
                        choices=["dpcm", "neural", "mp3", "opus", "encodec"],
                        default=["dpcm", "neural", "mp3", "opus", "encodec"])
    parser.add_argument("--dpcm-bitrate", type=float,
                        choices=[16, 32, 64, 128], default=64,
                        help="Target DPCM bitrate in kbps.")
    parser.add_argument("--dpcm-entropy", choices=["huffman", "deflate"],
                        default="huffman",
                        help="Residual entropy coder for DPCM.")
    parser.add_argument("--mp3-bitrates", nargs="+", type=int,
                        default=[16, 32])
    parser.add_argument("--opus-bitrates", nargs="+", type=int,
                        default=[16, 24, 32])
    parser.add_argument("--encodec-bandwidths", nargs="+", type=float,
                        default=[1.5, 3.0, 6.0])
    parser.add_argument("--sample-rate", type=int, default=16000,
                        help="Evaluation sample rate (the app uses 16000).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"],
                        default="auto")
    parser.add_argument("--lsd-floor-db", type=float, default=None,
                        help="Clamp LSD this many dB below the reference peak.")
    parser.add_argument("--no-perceptual", action="store_true",
                        help="Skip STOI/PESQ even if installed.")
    parser.add_argument("--save-audio", action="store_true",
                        help="Write the decoded WAV for every clip and codec.")
    args = parser.parse_args()

    if (
        "dpcm" in args.codecs
        and args.dpcm_bitrate == 16
        and args.dpcm_entropy == "huffman"
    ):
        parser.error(
            "16 kbps is not offered for Huffman; use --dpcm-entropy deflate."
        )

    input_dir = Path(args.input_dir)
    clips = find_clips(input_dir)

    if not clips:
        raise SystemExit(f"No WAV/FLAC clips found under {input_dir}")

    output_dir = Path(args.output_dir)
    sr = args.sample_rate

    print(f"{len(clips)} clips | evaluating at {sr} Hz mono", flush=True)

    rows = []

    for label, factory in build_codecs(args):
        print(f"\n== {label} ==", flush=True)

        try:
            codec = factory()
            codec.warmup()
        except Exception as exc:
            print(f"  could not load: {exc}", flush=True)
            rows.append({"Clip": "*", "Codec": label,
                         "Status": f"error: {exc}"})
            continue

        for clip in clips:
            name = clip.relative_to(input_dir).with_suffix("")

            try:
                reference = load_audio(clip, sr).numpy()

                row, decoded = evaluate_codec(
                    codec, reference, sr,
                    lsd_floor_db=args.lsd_floor_db,
                    perceptual=not args.no_perceptual,
                )

                rows.append({"Clip": str(name), **row, "Status": "ok"})

                if args.save_audio:
                    out = (output_dir / "audio" / safe_name(label)
                           / name.with_suffix(".wav"))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out), decoded[:len(reference)], sr)

                print(
                    f"  {name} | {row['Rate (kbps)']:.2f} kbps "
                    f"({row['Rate kind']}) | SNR {row['SNR (dB)']:.2f} dB "
                    f"| LSD {row['LSD (dB)']:.2f} dB",
                    flush=True,
                )

            except Exception as exc:
                rows.append({"Clip": str(name), "Codec": label,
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

    columns += [
        ("Delay ms", "Delay (ms)", ".1f"),
        ("Enc s", "Encode (s)", ".3f"),
        ("Dec s", "Decode (s)", ".3f"),
    ]

    print("\nSummary")
    print_table(summary, columns)

    failures = [r for r in rows if r.get("Status") != "ok"]

    if failures:
        print(f"\n{len(failures)} failed (see ERROR lines above).")


if __name__ == "__main__":
    main()