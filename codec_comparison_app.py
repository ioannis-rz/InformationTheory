import csv
import io
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from math import gcd
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import correlate, resample_poly, stft


st.set_page_config(page_title="Audio Codec Comparison", layout="wide")
st.title("Audio Codec Comparison")
st.caption(
    "Compare the original audio with your neural codec, MP3, and Meta EnCodec "
    "at several bitrates. All signals are evaluated at 16 kHz, mono, after "
    "delay alignment."
)

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

EVAL_SR = 16000          # every signal is compared at this rate
MAX_LAG = 4096           # samples searched when aligning codec delay
PCM_BYTES_PER_SAMPLE = 2  # reference: 16-bit PCM

NCODEC_HEADER = "<4sBIIHHI"
NCODEC_HEADER_SIZE = struct.calcsize(NCODEC_HEADER)


# ---------------------------------------------------------------- audio utils

def load_mono(path):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


def resample_audio(audio, source_sr, target_sr):
    if source_sr == target_sr:
        return audio.astype(np.float32)

    g = gcd(source_sr, target_sr)
    return resample_poly(
        audio, target_sr // g, source_sr // g
    ).astype(np.float32)


def estimate_delay(reference, reconstructed, max_lag=MAX_LAG):
    """Return the lag L (samples) at which the reconstruction best matches
    the reference. L < 0 means the reconstruction is delayed by -L samples
    (typical for MP3 encoder + decoder delay)."""

    n = min(len(reference), len(reconstructed))

    if n == 0:
        raise ValueError("Audio is empty.")

    corr = correlate(reference, reconstructed, mode="full", method="fft")
    lags = np.arange(-(len(reconstructed) - 1), len(reference))

    mask = np.abs(lags) <= max_lag

    return int(lags[mask][np.argmax(corr[mask])])


def apply_delay(reference, reconstructed, lag):
    if lag <= 0:
        rec = reconstructed[-lag:]
    else:
        rec = np.concatenate([np.zeros(lag, dtype=np.float32), reconstructed])

    n = min(len(reference), len(rec))

    return reference[:n], rec[:n]


# ------------------------------------------------------------------- metrics

def optional_perceptual(ref, rec, sr):
    """STOI and PESQ, only if the optional packages are installed."""

    out = {}

    try:
        from pystoi import stoi
        out["STOI"] = float(stoi(ref, rec, sr, extended=False))
    except Exception:
        pass

    try:
        from pesq import pesq
        out["PESQ (wb)"] = float(pesq(sr, ref, rec, "wb"))
    except Exception:
        pass

    return out


def calculate_metrics(reference, reconstructed, sr):
    lag = estimate_delay(reference, reconstructed)
    x, y = apply_delay(reference, reconstructed, lag)

    error = x - y
    noise_power = np.mean(error ** 2) + 1e-12
    signal_power = np.mean(x ** 2) + 1e-12

    snr = 10 * np.log10(signal_power / noise_power)

    _, _, X = stft(x, fs=sr, nperseg=512, noverlap=384)
    _, _, Y = stft(y, fs=sr, nperseg=512, noverlap=384)

    db_x = 20 * np.log10(np.abs(X) + 1e-8)
    db_y = 20 * np.log10(np.abs(Y) + 1e-8)

    # Per-frame RMS over frequency, then mean over frames.
    lsd = np.mean(np.sqrt(np.mean((db_x - db_y) ** 2, axis=0)))

    metrics = {
        "SNR (dB)": float(snr),
        "LSD (dB)": float(lsd),
        "Delay (ms)": float(-lag / sr * 1000),
    }

    metrics.update(optional_perceptual(x, y, sr))

    return metrics, y


def rate_fields(compressed_bytes, duration, n_samples, kind):
    return {
        "Rate (kbps)": compressed_bytes * 8 / max(duration, 1e-9) / 1000,
        "Rate kind": kind,
        "Compression vs 16-bit PCM": (
            n_samples * PCM_BYTES_PER_SAMPLE / max(compressed_bytes, 1)
        ),
    }


def pack_indices(indices):
    """indices: int array [stages, frames], values < 128 -> bytes.
    7 bits per index, least significant bit first: the same layout as
    scripts/encode.py, so files are interchangeable with scripts/decode.py."""

    flat = np.asarray(indices).reshape(-1).astype(np.uint16)
    bits = ((flat[:, None] >> np.arange(7)) & 1).astype(np.uint8).reshape(-1)

    return np.packbits(bits, bitorder="little").tobytes()


def unpack_indices(packed, count):
    bits = np.unpackbits(
        np.frombuffer(packed, dtype=np.uint8), bitorder="little"
    )

    if bits.size < count * 7:
        raise ValueError("Packed index data is incomplete")

    bits = bits[: count * 7].reshape(count, 7).astype(np.int64)

    return (bits << np.arange(7)).sum(axis=1)


def parse_ncodec(data):
    if len(data) < NCODEC_HEADER_SIZE:
        raise ValueError("Invalid or incomplete ncodec data")

    magic, version, sr, samples, stages, codebook, frames = struct.unpack(
        NCODEC_HEADER, data[:NCODEC_HEADER_SIZE]
    )

    if magic != b"NCOD":
        raise ValueError("Not a valid ncodec stream")

    indices = unpack_indices(
        data[NCODEC_HEADER_SIZE:], stages * frames
    ).reshape(stages, frames)

    return sr, samples, codebook, indices


def ncodec_entropy_kbps(data, duration):
    """Zeroth-order empirical entropy of the stored indices, in kbps.

    This is the rate an ideal per-stage entropy coder (no temporal context)
    could reach on this file, ignoring the header. It is an estimate for
    the file at hand, not a property of the codec in general."""

    _, _, codebook, indices = parse_ncodec(data)
    stages, frames = indices.shape

    total_bits = 0.0

    for stage in range(stages):
        counts = np.bincount(indices[stage], minlength=codebook).astype(float)
        p = counts[counts > 0] / counts.sum()
        total_bits += float(-(p * np.log2(p)).sum()) * frames

    return total_bits / max(duration, 1e-9) / 1000


@st.cache_resource(show_spinner=False)
def get_own_model(checkpoint_path, mtime):
    """Load the neural codec once. mtime is part of the cache key, so a
    newly trained checkpoint is picked up automatically."""

    import torch
    from audiocodec.models.neural.model import NeuralAudioCodec

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    cfg = state["config"]

    model = NeuralAudioCodec(
        tuple(cfg["channels"]),
        cfg["latent_dim"],
        cfg["num_quantizers"],
        cfg["codebook_size"],
    ).to(device)

    model.load_state_dict(state["model_state_dict"])
    model.eval()

    # Warm-up pass so the first real file is not slower than the rest.
    chunk = int(cfg["sample_rate"] * cfg["segment_seconds"])

    with torch.inference_mode():
        idx = model.encode_indices(torch.zeros(1, 1, chunk, device=device))
        model.decoder(model.quantizer.decode_indices(idx))

    return model, cfg, device


def encode_ncodec(model, cfg, device, audio, audio_sr, batch_chunks=16):
    import torch

    if cfg["codebook_size"] > 128:
        raise ValueError("The 7-bit file format supports codebooks up to 128.")

    sr = cfg["sample_rate"]
    audio = resample_audio(audio, audio_sr, sr)
    n = len(audio)

    chunk = int(sr * cfg["segment_seconds"])
    x = torch.from_numpy(audio)
    x = torch.nn.functional.pad(x, (0, (-n) % chunk))
    chunks = x.view(-1, 1, chunk)

    parts = []

    with torch.inference_mode():
        for i in range(0, chunks.shape[0], batch_chunks):
            idx = model.encode_indices(chunks[i:i + batch_chunks].to(device))
            parts.append(idx.cpu().numpy())

    idx = np.concatenate(parts, axis=0)            # [chunks, stages, T]
    stages = idx.shape[1]
    idx = idx.transpose(1, 0, 2).reshape(stages, -1)  # [stages, frames]

    header = struct.pack(
        NCODEC_HEADER, b"NCOD", 1, sr, n,
        stages, cfg["codebook_size"], idx.shape[1],
    )

    return header + pack_indices(idx)


def decode_ncodec(model, cfg, device, data, batch_chunks=16):
    import torch

    sr, samples, codebook, indices = parse_ncodec(data)
    stages, frames = indices.shape

    frames_per_chunk = (
        int(cfg["sample_rate"] * cfg["segment_seconds"])
        // (2 ** len(cfg["channels"]))
    )

    if frames % frames_per_chunk:
        raise ValueError("Frame count is not a whole number of chunks.")

    chunks = indices.reshape(stages, -1, frames_per_chunk).transpose(1, 0, 2)

    outs = []

    with torch.inference_mode():
        for i in range(0, chunks.shape[0], batch_chunks):
            idx = torch.from_numpy(
                np.ascontiguousarray(chunks[i:i + batch_chunks])
            ).long().to(device)

            z = model.quantizer.decode_indices(idx)
            outs.append(model.decoder(z)[:, 0, :].cpu().numpy())

    audio = np.concatenate(outs, axis=0).reshape(-1)[:samples]

    return audio.astype(np.float32), sr


# --------------------------------------------------------------------- plots

def spectrogram_db(audio, sr):
    f, t, z = stft(audio, fs=sr, nperseg=512, noverlap=384)
    return f, t, 20 * np.log10(np.abs(z) + 1e-8)


def plot_spectrograms(items, sr):
    specs = [(name, *spectrogram_db(audio, sr)) for name, audio in items]

    all_db = np.concatenate([s[3].ravel() for s in specs])
    vmin = np.percentile(all_db, 5)
    vmax = np.percentile(all_db, 99)

    cols = st.columns(2)

    for i, (name, f, t, db) in enumerate(specs):
        fig, ax = plt.subplots(figsize=(8, 3.4))

        mesh = ax.pcolormesh(
            t, f, db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax
        )

        ax.set_ylim(0, min(8000, sr / 2))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(name)

        fig.colorbar(mesh, ax=ax, label="Magnitude (dB)")

        cols[i % 2].pyplot(fig)
        plt.close(fig)


def plot_rate_distortion(rows):
    """Rate vs quality, one point per codec setting."""

    if not rows:
        return

    panels = [("SNR (dB)", "SNR (dB), higher is better"),
              ("LSD (dB)", "LSD (dB), lower is better")]

    if any("STOI" in r for r in rows):
        panels.append(("STOI", "STOI, higher is better"))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))

    if len(panels) == 1:
        axes = [axes]

    families = sorted({r["Family"] for r in rows})
    colors = {fam: f"C{i}" for i, fam in enumerate(families)}

    for ax, (key, label) in zip(axes, panels):
        for fam in families:
            pts = [r for r in rows if r["Family"] == fam and key in r]

            if not pts:
                continue

            ax.scatter(
                [p["Rate (kbps)"] for p in pts],
                [p[key] for p in pts],
                label=fam,
                color=colors[fam],
            )

        ax.set_xscale("log")
        ax.set_xlabel("Rate (kbps, log scale)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[0].legend()
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------ codec runners

def get_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "FFmpeg provider is missing. Install it with: "
            "python -m pip install imageio-ffmpeg"
        ) from exc


def ffmpeg(args):
    result = subprocess.run(
        [get_ffmpeg(), "-y", *args], capture_output=True, text=True
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr or "FFmpeg failed.")


@st.cache_resource(show_spinner=False)
def get_encodec_model():
    import torch
    from encodec import EncodecModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EncodecModel.encodec_model_24khz().to(device)
    model.eval()

    return model, device


def run_encodec(audio, sr, target_bandwidth):
    try:
        import torch
        from encodec.utils import convert_audio
        model, device = get_encodec_model()
    except ImportError as exc:
        raise RuntimeError(
            "EnCodec package is not installed. "
            "Install it with: pip install encodec"
        ) from exc

    model.set_target_bandwidth(float(target_bandwidth))

    wav = torch.from_numpy(audio).float()[None, None, :]
    wav = convert_audio(wav, sr, model.sample_rate, model.channels).to(device)

    t0 = time.perf_counter()

    with torch.inference_mode():
        encoded = model.encode(wav)

    if device == "cuda":
        torch.cuda.synchronize()

    encode_s = time.perf_counter() - t0
    t0 = time.perf_counter()

    with torch.inference_mode():
        decoded = model.decode(encoded)

    out = decoded[0, 0].detach().cpu().numpy()
    decode_s = time.perf_counter() - t0

    return resample_audio(out, model.sample_rate, sr), encode_s, decode_s


# ------------------------------------------------------------------------ UI

uploaded = st.file_uploader(
    "Upload an audio file (WAV or FLAC)", type=["wav", "flac"]
)

with st.sidebar:
    st.header("Settings")

    checkpoint_text = st.text_input(
        "Your codec checkpoint", "checkpoints/best.pt"
    )

    run_own = st.checkbox("Run my .ncodec model", value=True)

    run_mp3 = st.checkbox("Run MP3", value=True)
    mp3_bitrates = st.multiselect(
        "MP3 bitrates",
        ["16k", "24k", "32k", "48k", "64k", "96k", "128k", "192k"],
        default=["32k", "64k", "128k"],
    )

    enable_encodec = st.checkbox("Run Meta EnCodec", value=True)
    encodec_bandwidths = st.multiselect(
        "EnCodec bandwidths (kbps)", [1.5, 3.0, 6.0, 12.0, 24.0],
        default=[1.5, 3.0, 6.0],
    )

    st.caption(
        "STOI / PESQ appear if installed: pip install pystoi pesq"
    )


# ---------------------------------------------------------- model start-up
# Both models are loaded once and kept in memory (st.cache_resource), so the
# start-up cost is paid when the app opens, not for every file.

own_bundle = None
own_error = None

if run_own:
    checkpoint = (PROJECT_DIR / checkpoint_text).resolve()

    try:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        t0 = time.perf_counter()

        with st.spinner("Loading your codec..."):
            own_bundle = get_own_model(
                str(checkpoint), checkpoint.stat().st_mtime
            )

        waited = time.perf_counter() - t0

        st.sidebar.success(
            f"Your codec ready on {own_bundle[2]} "
            f"(this run waited {waited:.1f} s)"
        )

    except Exception as exc:
        own_error = str(exc)
        st.sidebar.error(f"Your codec failed to load: {exc}")

if enable_encodec and encodec_bandwidths:
    try:
        t0 = time.perf_counter()

        with st.spinner("Loading EnCodec (first run may download weights)..."):
            _, encodec_device = get_encodec_model()

        st.sidebar.success(
            f"EnCodec ready on {encodec_device} "
            f"(this run waited {time.perf_counter() - t0:.1f} s)"
        )

    except Exception as exc:
        st.sidebar.error(f"EnCodec failed to load: {exc}")


# ------------------------------------------------------------------ analysis

if uploaded:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)

        input_path = temp / uploaded.name
        input_path.write_bytes(uploaded.getvalue())

        raw, raw_sr = load_mono(input_path)
        original = resample_audio(raw, raw_sr, EVAL_SR)

        duration = len(original) / EVAL_SR
        n_samples = len(original)

        st.write(
            f"**Duration:** {duration:.2f} s  |  "
            f"**Source sample rate:** {raw_sr:,} Hz  |  "
            f"**Evaluated at:** {EVAL_SR:,} Hz mono"
        )

        reconstructions = [("Original", original)]
        metric_rows = []
        errors = []

        # ----------------------------------------------------- own codec
        if run_own:
            try:
                if own_bundle is None:
                    raise RuntimeError(own_error or "Model not loaded.")

                model, cfg, device = own_bundle

                t0 = time.perf_counter()
                data = encode_ncodec(model, cfg, device, original, EVAL_SR)
                encode_time = time.perf_counter() - t0

                t0 = time.perf_counter()
                own_raw, own_sr = decode_ncodec(model, cfg, device, data)
                decode_time = time.perf_counter() - t0

                own_audio = resample_audio(own_raw, own_sr, EVAL_SR)

                metrics, aligned = calculate_metrics(
                    original, own_audio, EVAL_SR
                )

                label = "Your Neural Codec"
                reconstructions.append((label, own_audio))

                metric_rows.append({
                    "Codec": label,
                    "Family": "Neural (yours)",
                    **rate_fields(len(data), duration, n_samples,
                                  "actual stream (packed 7-bit)"),
                    "Entropy-bound rate (kbps)": ncodec_entropy_kbps(
                        data, duration
                    ),
                    **metrics,
                    "Encode (s)": encode_time,
                    "Decode (s)": decode_time,
                })

            except Exception as exc:
                errors.append(f"Your codec: {exc}")

        # ------------------------------------------------------------ MP3
        if run_mp3:
            for bitrate in mp3_bitrates:
                mp3_path = temp / f"compressed_{bitrate}.mp3"
                mp3_wav_path = temp / f"mp3_{bitrate}.wav"

                try:
                    t0 = time.perf_counter()
                    ffmpeg(["-i", str(input_path), "-ac", "1",
                            "-ar", str(EVAL_SR), "-b:a", bitrate,
                            str(mp3_path)])
                    encode_time = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    ffmpeg(["-i", str(mp3_path), str(mp3_wav_path)])
                    decode_time = time.perf_counter() - t0

                    mp3_audio, mp3_sr = load_mono(mp3_wav_path)
                    mp3_audio = resample_audio(mp3_audio, mp3_sr, EVAL_SR)

                    metrics, aligned = calculate_metrics(
                        original, mp3_audio, EVAL_SR
                    )

                    label = f"MP3 ({bitrate})"
                    reconstructions.append((label, mp3_audio))

                    metric_rows.append({
                        "Codec": label,
                        "Family": "MP3",
                        **rate_fields(mp3_path.stat().st_size, duration,
                                      n_samples, "actual file"),
                        **metrics,
                        "Encode (s)": encode_time,
                        "Decode (s)": decode_time,
                    })

                except Exception as exc:
                    errors.append(f"MP3 {bitrate}: {exc}")

        # -------------------------------------------------------- EnCodec
        if enable_encodec:
            for bandwidth in encodec_bandwidths:
                try:
                    enc_audio, encode_time, decode_time = run_encodec(
                        original, EVAL_SR, bandwidth
                    )

                    metrics, aligned = calculate_metrics(
                        original, enc_audio, EVAL_SR
                    )

                    label = f"EnCodec ({bandwidth} kbps)"
                    reconstructions.append((label, enc_audio))

                    nominal_bytes = int(duration * bandwidth * 1000 / 8)

                    metric_rows.append({
                        "Codec": label,
                        "Family": "EnCodec",
                        **rate_fields(nominal_bytes, duration, n_samples,
                                      "nominal (model setting)"),
                        **metrics,
                        "Encode (s)": encode_time,
                        "Decode (s)": decode_time,
                    })

                except Exception:
                    errors.append(
                        f"EnCodec {bandwidth} kbps error:\n"
                        f"{traceback.format_exc()}"
                    )

        # ---------------------------------------------------------- output
        if metric_rows:
            st.subheader("Rate versus quality")
            plot_rate_distortion(metric_rows)

            st.subheader("Metrics")
            st.dataframe(metric_rows, use_container_width=True,
                         hide_index=True)

            keys = []
            for row in metric_rows:
                for k in row:
                    if k not in keys:
                        keys.append(k)

            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=keys)
            writer.writeheader()
            writer.writerows(metric_rows)

            st.download_button(
                "Download metrics CSV", buffer.getvalue(),
                file_name="codec_metrics.csv", mime="text/csv"
            )

        st.subheader("Spectrogram comparison")
        plot_spectrograms(reconstructions, EVAL_SR)

        st.subheader("Audio comparison")
        st.caption(
            "Listen to the original and each reconstruction. "
            "Playback is the unaligned codec output, trimmed to the "
            "original length."
        )

        for name, audio in reconstructions:
            st.markdown(f"**{name}**")

            clip = audio[:len(original)]

            audio_bytes = io.BytesIO()
            sf.write(audio_bytes, clip, EVAL_SR, format="WAV",
                     subtype="PCM_16")

            st.audio(audio_bytes.getvalue(), format="audio/wav")

        for error in errors:
            st.warning(error)

        st.caption(
            "Metrics are computed after delay alignment (see the Delay "
            "column). Models are loaded once and kept in memory, so the "
            "timings exclude model loading. Rate kinds differ: MP3 and "
            "your codec use real sizes, EnCodec uses its configured "
            "bandwidth. The entropy-bound rate is a zeroth-order estimate "
            "for this file. SNR, LSD, STOI and PESQ are objective metrics, "
            "not a listening test."
        )

else:
    st.info("Upload a WAV or FLAC file to generate the comparison.")