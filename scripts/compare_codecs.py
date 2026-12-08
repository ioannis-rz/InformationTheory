"""Compare a trained prototype, FFmpeg MP3, and optionally pretrained EnCodec.

Run from the project root. Input files may be WAV, FLAC, or OGG.
The script resamples all inputs/decoded outputs to the prototype's sample rate
before computing metrics. MP3 bitrate is actual; neural prototype rate is a
fixed-width latent-index estimate, NOT a packed-file bitrate.
"""
import argparse
import csv
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft
import torch

from audiocodec.audio_io import load_audio
from audiocodec.models.neural.model import NeuralAudioCodec

SUPPORTED = {".wav", ".flac", ".ogg"}


def read_mono(path, sr):
    x, source_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if source_sr != sr:
        g = math.gcd(source_sr, sr)
        x = resample_poly(x, sr // g, source_sr // g).astype(np.float32)
    return np.clip(x, -1, 1)


def write_wav(path, x, sr):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), sr)


def metrics(reference, reconstruction, sr):
    n = min(len(reference), len(reconstruction))
    reference, reconstruction = reference[:n], reconstruction[:n]
    err = reference - reconstruction
    mse = float(np.mean(err ** 2)) if n else float("nan")
    snr = 10 * np.log10((np.mean(reference ** 2) + 1e-12) / (mse + 1e-12))
    _, _, a = stft(reference, fs=sr, nperseg=1024, noverlap=768)
    _, _, b = stft(reconstruction, fs=sr, nperseg=1024, noverlap=768)
    mag_a, mag_b = np.abs(a), np.abs(b)
    lsd = float(np.mean(np.sqrt(np.mean((20 * np.log10(mag_a + 1e-7) - 20 * np.log10(mag_b + 1e-7)) ** 2, axis=0))))
    return {"snr_db": snr, "mse": mse, "log_spectral_distance_db": lsd}


def run_mp3(input_path, output_wav, bitrate, sr):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found. Install it and ensure ffmpeg is on PATH.")
    with tempfile.TemporaryDirectory() as td:
        mp3_path = Path(td) / "encoded.mp3"
        t0 = time.perf_counter()
        subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(input_path),
                        "-ac", "1", "-ar", str(sr), "-b:a", f"{bitrate}k", str(mp3_path)], check=True)
        encode_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(mp3_path),
                        "-ac", "1", "-ar", str(sr), str(output_wav)], check=True)
        decode_s = time.perf_counter() - t0
        size = mp3_path.stat().st_size
        duration = len(read_mono(input_path, sr)) / sr
        actual_kbps = size * 8 / max(duration, 1e-9) / 1000
        return encode_s, decode_s, size, actual_kbps


def load_neural(checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    c = state["config"]
    model = NeuralAudioCodec(tuple(c["channels"]), c["latent_dim"], c["num_quantizers"], c["codebook_size"]).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, c


def run_neural(input_path, output_wav, model, config, device):
    sr = config["sample_rate"]
    x = load_audio(input_path, sr)
    chunk_len = int(sr * config.get("segment_seconds", 1.0))
    factor = 2 ** len(config["channels"])
    ys, total_codes = [], 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(x), chunk_len):
            part = x[start:start + chunk_len]
            part = torch.nn.functional.pad(part, (0, max(0, chunk_len - len(part))))
            part = torch.nn.functional.pad(part, (0, (-part.numel()) % factor))
            pred, codes, _, _ = model(part[None, None].to(device))
            ys.append(pred.squeeze().cpu().numpy()[:min(chunk_len, len(x) - start)])
            total_codes += codes.shape[-1]
    elapsed = time.perf_counter() - t0
    y = np.concatenate(ys)[:len(x)]
    write_wav(output_wav, y, sr)
    bits_per_latent_frame = config["num_quantizers"] * math.ceil(math.log2(config["codebook_size"]))
    estimate_kbps = bits_per_latent_frame * total_codes / (len(x) / sr) / 1000
    return elapsed, 0.0, estimate_kbps


def run_encodec(input_path, output_wav, bandwidth, target_sr, device):
    try:
        from encodec import EncodecModel
    except ImportError as e:
        raise RuntimeError("Optional EnCodec dependency missing. Install with: pip install encodec") from e
    # Official 24 kHz mono model; input is resampled for this model and output back to target_sr.
    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(bandwidth)
    model.to(device).eval()
    x = read_mono(input_path, 24000)
    audio = torch.from_numpy(x).to(device)[None, None, :]
    t0 = time.perf_counter()
    with torch.inference_mode():
        encoded = model.encode(audio)
    enc_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    with torch.inference_mode():
        decoded = model.decode(encoded)
    dec_s = time.perf_counter() - t0
    y = decoded.squeeze().cpu().numpy()
    if target_sr != 24000:
        g = math.gcd(24000, target_sr)
        y = resample_poly(y, target_sr // g, 24000 // g).astype(np.float32)
    write_wav(output_wav, y, target_sr)
    # EnCodec's configured target bandwidth is its nominal rate; container overhead not represented here.
    return enc_s, dec_s, bandwidth


def main():
    p = argparse.ArgumentParser(description="Compare audio codecs on a shared folder of audio clips.")
    p.add_argument("--input-dir", default="data/compare", help="Folder of WAV/FLAC/OGG test clips")
    p.add_argument("--output-dir", default="results/comparison")
    p.add_argument("--checkpoint", default="checkpoints/best.pt", help="Trained prototype checkpoint")
    p.add_argument("--codecs", nargs="+", choices=["mp3", "neural", "encodec"], default=["mp3", "neural"])
    p.add_argument("--mp3-bitrates", nargs="+", type=int, default=[64, 96, 128])
    p.add_argument("--encodec-bandwidth", type=float, default=3.0, help="EnCodec nominal bandwidth in kbps")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    files = sorted(f for f in Path(args.input_dir).rglob("*") if f.suffix.lower() in SUPPORTED)
    if not files:
        raise SystemExit(f"No WAV/FLAC/OGG test clips found under {args.input_dir}")
    if "neural" in args.codecs:
        if not Path(args.checkpoint).exists():
            raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Train the prototype first, or omit neural.")
        neural, cfg = load_neural(args.checkpoint, device)
        sr = cfg["sample_rate"]
    else:
        sr = 16000
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for file in files:
        ref = read_mono(file, sr)
        stem = file.relative_to(args.input_dir).with_suffix("")
        for codec in args.codecs:
            rates = args.mp3_bitrates if codec == "mp3" else [None]
            for rate in rates:
                label = f"mp3_{rate}kbps" if codec == "mp3" else ("neural_proto" if codec == "neural" else f"encodec_{args.encodec_bandwidth}kbps")
                reconstructed = output_dir / "audio" / label / stem.with_suffix(".wav")
                reconstructed.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if codec == "mp3":
                        enc_s, dec_s, size, actual_rate = run_mp3(file, reconstructed, rate, sr)
                        rate_kind = "actual_file_kbps"
                    elif codec == "neural":
                        enc_s, dec_s, est_rate = run_neural(file, reconstructed, neural, cfg, device)
                        size, actual_rate, rate_kind = "", est_rate, "estimated_latent_kbps"
                    else:
                        enc_s, dec_s, nominal_rate = run_encodec(file, reconstructed, args.encodec_bandwidth, sr, device)
                        size, actual_rate, rate_kind = "", nominal_rate, "nominal_model_kbps"
                    rec = read_mono(reconstructed, sr)
                    m = metrics(ref, rec, sr)
                    rows.append({"clip": str(stem), "codec": label, "sample_rate": sr, "duration_s": len(ref)/sr,
                                 "rate_kbps": actual_rate, "rate_kind": rate_kind, "compressed_bytes": size,
                                 "encode_seconds": enc_s, "decode_seconds": dec_s, **m, "status": "ok"})
                    print(f"{stem} | {label} | rate={actual_rate:.2f} kbps ({rate_kind}) | SNR={m['snr_db']:.2f} dB | LSD={m['log_spectral_distance_db']:.2f} dB")
                except Exception as e:
                    rows.append({"clip": str(stem), "codec": label, "status": f"ERROR: {e}"})
                    print(f"ERROR {stem} / {label}: {e}")
    csv_path = output_dir / "metrics.csv"
    keys = sorted({k for row in rows for k in row})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved results: {csv_path}\nReconstructed samples: {output_dir / 'audio'}")
    print("Note: neural prototype rate is theoretical fixed-width latent rate, not actual compressed-file size.")
    print("MP3 bitrate/file size are measured. EnCodec rate is its configured nominal bandwidth.")

if __name__ == "__main__":
    main()
