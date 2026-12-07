
from pathlib import Path
import subprocess
import tempfile
import time
import sys
import traceback
import io
import numpy as np
import soundfile as sf
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import stft, resample_poly
from math import gcd


st.set_page_config(page_title="Audio Codec Comparison", layout="wide")
st.title("Audio Codec Comparison")
st.caption("Compare the original audio with your neural codec, MP3, and Meta EnCodec.")

PROJECT_DIR = Path(__file__).resolve().parent
ENCODE_SCRIPT = PROJECT_DIR / "scripts" / "encode.py"
DECODE_SCRIPT = PROJECT_DIR / "scripts" / "decode.py"


def load_mono(path):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return audio, sr


def resample_audio(audio, source_sr, target_sr):
    if source_sr == target_sr:
        return audio.astype(np.float32)

    g = gcd(source_sr, target_sr)
    return resample_poly(
        audio,
        target_sr // g,
        source_sr // g
    ).astype(np.float32)


def align(reference, reconstructed):
    n = min(len(reference), len(reconstructed))

    if n == 0:
        raise ValueError("Audio is empty.")

    return reference[:n], reconstructed[:n]


def calculate_metrics(reference, reconstructed, compressed_bytes, duration):
    x, y = align(reference, reconstructed)

    error = x - y
    noise_power = np.mean(error ** 2) + 1e-12
    signal_power = np.mean(x ** 2) + 1e-12

    snr = 10 * np.log10(signal_power / noise_power)

    bitrate = compressed_bytes * 8 / max(duration, 1e-9) / 1000

    ratio = (len(reference) * 4) / max(compressed_bytes, 1)

    _, _, X = stft(
        x,
        fs=16000,
        nperseg=512,
        noverlap=384
    )

    _, _, Y = stft(
        y,
        fs=16000,
        nperseg=512,
        noverlap=384
    )

    mag_x = np.abs(X) + 1e-8
    mag_y = np.abs(Y) + 1e-8

    spectral_db_x = 20 * np.log10(mag_x)
    spectral_db_y = 20 * np.log10(mag_y)

    lsd = np.sqrt(np.mean((spectral_db_x - spectral_db_y) ** 2))

    return {
        "SNR (dB)": float(snr),
        "LSD (dB)": float(lsd),
        "Bitrate (kbps)": float(bitrate),
        "Compression ratio": float(ratio),
    }


def spectrogram_db(audio, sr):
    f, t, z = stft(
        audio,
        fs=sr,
        nperseg=512,
        noverlap=384
    )

    db = 20 * np.log10(np.abs(z) + 1e-8)

    return f, t, db


def plot_spectrograms(items, sr):
    specs = [
        (name, *spectrogram_db(audio, sr))
        for name, audio in items
    ]

    all_db = np.concatenate([
        s[3].ravel()
        for s in specs
    ])

    vmin = np.percentile(all_db, 5)
    vmax = np.percentile(all_db, 99)

    cols = st.columns(2)

    for i, (name, f, t, db) in enumerate(specs):
        fig, ax = plt.subplots(figsize=(8, 3.4))

        mesh = ax.pcolormesh(
            t,
            f,
            db,
            shading="auto",
            cmap="magma",
            vmin=vmin,
            vmax=vmax
        )

        ax.set_ylim(0, min(8000, sr / 2))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(name)

        fig.colorbar(
            mesh,
            ax=ax,
            label="Magnitude (dB)"
        )

        cols[i % 2].pyplot(fig)
        plt.close(fig)


def run_script(script, checkpoint, source, output):
    if not script.exists():
        raise FileNotFoundError(
            f"Codec script not found: {script}"
        )

    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--input",
            str(source),
            "--output",
            str(output)
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr or result.stdout or "Codec script failed."
        )

    return result.stdout


def get_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "FFmpeg provider is missing. Install it with: "
            "python -m pip install imageio-ffmpeg"
        ) from exc


def make_mp3(source_path, output_path, bitrate):
    result = subprocess.run(
        [
            get_ffmpeg(),
            "-y",
            "-i",
            str(source_path),
            "-b:a",
            bitrate,
            str(output_path)
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr or "FFmpeg MP3 encoding failed."
        )


def run_encodec(audio, sr, target_bandwidth):
    try:
        import torch
        from encodec import EncodecModel
        from encodec.utils import convert_audio
    except ImportError as exc:
        raise RuntimeError(
            "EnCodec package is not installed. "
            "Install it with: pip install encodec"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = EncodecModel.encodec_model_24khz().to(device)

    model.set_target_bandwidth(float(target_bandwidth))
    model.eval()

    wav = torch.from_numpy(audio).float()[None, None, :]

    wav = convert_audio(
        wav,
        sr,
        model.sample_rate,
        model.channels
    ).to(device)

    with torch.no_grad():
        encoded = model.encode(wav)
        decoded = model.decode(encoded)

    output = decoded[0, 0].detach().cpu().numpy()

    output = resample_audio(
        output,
        model.sample_rate,
        sr
    )

    return output


uploaded = st.file_uploader(
    "Upload an audio file (WAV or FLAC)",
    type=["wav", "flac"]
)


with st.sidebar:
    st.header("Settings")

    checkpoint_text = st.text_input(
        "Your codec checkpoint",
        "checkpoints/best.pt"
    )

    mp3_bitrate = st.selectbox(
        "MP3 bitrate",
        ["32k", "64k", "96k", "128k", "192k"],
        index=2
    )

    encodec_bandwidth = st.selectbox(
        "EnCodec bandwidth (kbps)",
        [1.5, 3.0, 6.0, 12.0],
        index=1
    )

    run_own = st.checkbox(
        "Run my .ncodec model",
        value=True
    )

    run_mp3 = st.checkbox(
        "Run MP3",
        value=True
    )

    enable_encodec = st.checkbox(
        "Run Meta EnCodec",
        value=True
    )


if uploaded:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)

        input_path = temp / uploaded.name
        input_path.write_bytes(uploaded.getvalue())

        original, original_sr = load_mono(input_path)

        duration = len(original) / original_sr

        st.write(
            f"**Duration:** {duration:.2f} s  |  "
            f"**Sample rate:** {original_sr:,} Hz  |  "
            f"**Channels:** mono analysis"
        )

        reconstructions = [
            ("Original", original)
        ]

        metric_rows = []
        errors = []

        if run_own:
            checkpoint = (
                PROJECT_DIR / checkpoint_text
            ).resolve()

            ncodec_path = temp / "encoded.ncodec"
            own_wav_path = temp / "own_reconstruction.wav"

            try:
                start = time.perf_counter()

                run_script(
                    ENCODE_SCRIPT,
                    checkpoint,
                    input_path,
                    ncodec_path
                )

                encode_time = time.perf_counter() - start

                start = time.perf_counter()

                run_script(
                    DECODE_SCRIPT,
                    checkpoint,
                    ncodec_path,
                    own_wav_path
                )

                decode_time = time.perf_counter() - start

                own_audio, own_sr = load_mono(own_wav_path)

                own_audio = resample_audio(
                    own_audio,
                    own_sr,
                    original_sr
                )

                reconstructions.append(
                    ("Your Neural Codec", own_audio)
                )

                metrics = calculate_metrics(
                    original,
                    own_audio,
                    ncodec_path.stat().st_size,
                    duration
                )

                metrics["Encode time (s)"] = encode_time
                metrics["Decode time (s)"] = decode_time

                metric_rows.append({
                    "Codec": "Your Neural Codec",
                    **metrics
                })

            except Exception as exc:
                errors.append(f"Your codec: {exc}")

        if run_mp3:
            mp3_path = temp / "compressed.mp3"
            mp3_wav_path = temp / "mp3_reconstruction.wav"

            try:
                start = time.perf_counter()

                make_mp3(
                    input_path,
                    mp3_path,
                    mp3_bitrate
                )

                encode_time = time.perf_counter() - start

                result = subprocess.run(
                    [
                        get_ffmpeg(),
                        "-y",
                        "-i",
                        str(mp3_path),
                        str(mp3_wav_path)
                    ],
                    capture_output=True,
                    text=True
                )

                if result.returncode != 0:
                    raise RuntimeError(
                        result.stderr or "MP3 decoding failed."
                    )

                mp3_audio, mp3_sr = load_mono(mp3_wav_path)

                mp3_audio = resample_audio(
                    mp3_audio,
                    mp3_sr,
                    original_sr
                )

                reconstructions.append(
                    (f"MP3 ({mp3_bitrate})", mp3_audio)
                )

                metrics = calculate_metrics(
                    original,
                    mp3_audio,
                    mp3_path.stat().st_size,
                    duration
                )

                metrics["Encode time (s)"] = encode_time

                metric_rows.append({
                    "Codec": f"MP3 ({mp3_bitrate})",
                    **metrics
                })

            except Exception as exc:
                errors.append(f"MP3: {exc}")

        if enable_encodec:
            try:
                start = time.perf_counter()

                enc_audio = run_encodec(
                    original,
                    original_sr,
                    encodec_bandwidth
                )

                elapsed = time.perf_counter() - start

                estimated_bytes = int(
                    duration * encodec_bandwidth * 1000 / 8
                )

                reconstructions.append(
                    (f"Meta EnCodec ({encodec_bandwidth} kbps)", enc_audio)
                )

                metrics = calculate_metrics(
                    original,
                    enc_audio,
                    estimated_bytes,
                    duration
                )

                metrics["Encode + decode time (s)"] = elapsed

                metric_rows.append({
                    "Codec": f"Meta EnCodec ({encodec_bandwidth} kbps)",
                    **metrics
                })

            except Exception:
                errors.append(
                    f"EnCodec error:\n{traceback.format_exc()}"
                )

        st.subheader("Spectrogram comparison")
        plot_spectrograms(reconstructions, original_sr)

        st.subheader("Audio comparison")
        st.caption(
            "Listen to the original and each reconstructed signal "
            "to compare perceptual quality."
        )

        for i, (name, audio) in enumerate(reconstructions):
            st.markdown(f"**{name}**")

            audio_aligned, _ = align(original, audio)

            audio_bytes = io.BytesIO()
            sf.write(
                audio_bytes,
                audio_aligned,
                original_sr,
                format="WAV",
                subtype="PCM_16"
            )

            audio_data = audio_bytes.getvalue()

            st.audio(
                audio_data,
                format="audio/wav",
                autoplay=False
            )

        if metric_rows:
            st.subheader("Metrics")
            st.dataframe(
                metric_rows,
                use_container_width=True,
                hide_index=True
            )

        for error in errors:
            st.warning(error)

        st.caption(
            "Metrics compare aligned, mono audio. "
            "EnCodec bitrate and compression ratio are estimates "
            "based on the selected model bandwidth."
        )

else:
    st.info(
        "Upload a WAV or FLAC file to generate the spectrograms and metrics."
    )
