import csv
import hashlib
import io
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
from scipy.signal import stft


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from audiocodec.audio_io import load_audio
from audiocodec.evaluation.runner import evaluate_codec
from audiocodec.models.dpcm import DpcmCodec
from audiocodec.models.encodec import EncodecCodec
from audiocodec.models.mp3 import Mp3Codec
from audiocodec.models.neural.codec import NeuralCodec
from audiocodec.models.opus import OpusCodec


EVAL_SR = 16000

st.set_page_config(page_title="Audio Codec Comparison", layout="wide")


def open_comparison():
    st.session_state["app_page"] = "Compare codecs"


def open_overview():
    st.session_state["app_page"] = "Project overview"


if "app_page" not in st.session_state:
    st.session_state["app_page"] = "Project overview"
page = st.session_state["app_page"]

if page == "Project overview":
    st.title("How does audio compression work?")
    st.markdown(
        "This project compares several ways to represent audio using fewer "
        "bits, then measures and plays back what each method reconstructs."
    )

    st.header("The rate–distortion trade-off")
    st.markdown(
        "Compression balances **rate** (the number of bits used per second) "
        "against **distortion** (how much the reconstructed signal differs "
        "from the original). Lower rates usually require a less exact "
        "representation. The goal is not only to reduce the rate, but to "
        "preserve the parts of the sound that matter."
    )

    st.header("What the codecs do")
    st.markdown(
        "- **DPCM** predicts each sample from previous reconstructed samples "
        "and quantizes the prediction errors, exploiting temporal redundancy.\n"
        "- **MP3 and Opus** use perceptual audio coding to spend bits on "
        "information that is more important to human hearing.\n"
        "- **Meta EnCodec and the custom neural model** encode audio as "
        "quantized learned representations. EnCodec is pretrained; the "
        "project's model is a research prototype."
    )

    st.header("How to read the comparison")
    st.markdown(
        "The rate–distortion plot compares bitrate with **SNR** (higher is "
        "better) and **LSD** (lower is better); **STOI**, when available, "
        "estimates speech intelligibility. DPCM, MP3, and Opus rates use "
        "encoded payload sizes, while EnCodec reports its configured nominal "
        "bandwidth. Metrics are useful summaries, but listening to the "
        "reconstructions is important because no single score fully captures "
        "perceived audio quality."
    )
    st.button(
        "Start comparing", type="primary", on_click=open_comparison
    )
    st.stop()

st.title("Audio Codec Comparison")
st.caption(
    "Compare custom DPCM, your neural codec, MP3, Opus, and Meta EnCodec "
    "at 16 kHz mono. Metrics are computed after delay alignment."
)
st.button("Back to project overview", on_click=open_overview)


@st.cache_resource(show_spinner=False)
def get_neural_codec(checkpoint, mtime_ns, size):
    codec = NeuralCodec(checkpoint)
    codec.warmup()
    return codec


@st.cache_resource(show_spinner=False)
def get_mp3_codec(bitrate):
    codec = Mp3Codec(bitrate)
    codec.warmup()
    return codec


@st.cache_resource(show_spinner=False)
def get_opus_codec(bitrate):
    codec = OpusCodec(bitrate)
    codec.warmup()
    return codec


@st.cache_resource(show_spinner=False)
def get_dpcm_codec(target_kbps, entropy_coder):
    return DpcmCodec(target_kbps, entropy_coder)


@st.cache_resource(show_spinner=False)
def get_encodec_codec(bandwidth):
    codec = EncodecCodec(bandwidth)
    codec.warmup()
    return codec


def plot_spectrograms(items, sample_rate):
    columns = st.columns(2)
    spectrograms = []

    for name, audio in items:
        frequencies, times, values = stft(
            audio, fs=sample_rate, nperseg=512, noverlap=384
        )
        spectrograms.append(
            (name, frequencies, times, 20 * np.log10(np.abs(values) + 1e-8))
        )

    levels = np.concatenate([item[3].ravel() for item in spectrograms])
    vmin, vmax = np.percentile(levels, [5, 99])

    for index, (name, frequencies, times, values) in enumerate(spectrograms):
        fig, ax = plt.subplots(figsize=(8, 3.4))
        mesh = ax.pcolormesh(
            times, frequencies, values, shading="auto", cmap="magma",
            vmin=vmin, vmax=vmax,
        )
        ax.set_ylim(0, min(8000, sample_rate / 2))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(name)
        fig.colorbar(mesh, ax=ax, label="Magnitude (dB)")
        columns[index % 2].pyplot(fig)
        plt.close(fig)


def plot_rate_distortion(rows):
    panels = [
        ("SNR (dB)", "SNR (dB), higher is better"),
        ("LSD (dB)", "LSD (dB), lower is better"),
    ]
    if any("STOI" in row for row in rows):
        panels.append(("STOI", "STOI, higher is better"))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    axes = np.atleast_1d(axes)
    families = sorted({row["Family"] for row in rows})
    colors = {family: f"C{i}" for i, family in enumerate(families)}

    for ax, (metric, label) in zip(axes, panels):
        for family in families:
            points = [
                row for row in rows
                if row["Family"] == family and metric in row
            ]
            if points:
                ax.scatter(
                    [row["Rate (kbps)"] for row in points],
                    [row[metric] for row in points],
                    label=family,
                    color=colors[family],
                )
        ax.set_xscale("log")
        ax.set_xlabel("Rate (kbps, log scale)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[0].legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def selected_codecs(run_own, checkpoint_text, run_dpcm, dpcm_bitrate,
                    dpcm_entropy, run_mp3, bitrates,
                    run_opus, opus_bitrates, run_encodec, bandwidths):
    specs = []
    errors = []

    if run_own:
        checkpoint = (PROJECT_DIR / checkpoint_text).resolve()
        try:
            stat = checkpoint.stat()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
            path = str(checkpoint)
            mtime_ns = stat.st_mtime_ns
            size = stat.st_size
            specs.append({
                "key": ("neural", path, size, mtime_ns),
                "name": "Your Neural Codec",
                "factory": get_neural_codec,
                "args": (path, mtime_ns, size),
            })
        except OSError as exc:
            errors.append(f"Your codec failed to load: {exc}")

    if run_dpcm:
        dpcm_target = float(dpcm_bitrate)
        specs.append({
            "key": ("dpcm", dpcm_entropy, dpcm_target),
            "name": (
                f"DPCM ({dpcm_entropy}, target {dpcm_target:g} kbps)"
            ),
            "factory": get_dpcm_codec,
            "args": (dpcm_target, dpcm_entropy),
        })

    if run_mp3:
        for bitrate in bitrates:
            specs.append({
                "key": ("mp3", bitrate),
                "name": f"MP3 ({bitrate})",
                "factory": get_mp3_codec,
                "args": (bitrate,),
            })

    if run_opus:
        for bitrate in opus_bitrates:
            specs.append({
                "key": ("opus", bitrate),
                "name": f"Opus ({bitrate})",
                "factory": get_opus_codec,
                "args": (bitrate,),
            })

    if run_encodec:
        for bandwidth in bandwidths:
            bandwidth = float(bandwidth)
            specs.append({
                "key": ("encodec", bandwidth),
                "name": f"EnCodec ({bandwidth:g} kbps)",
                "factory": get_encodec_codec,
                "args": (bandwidth,),
            })

    return specs, errors


audio_source = st.radio(
    "Audio input", ["Upload file", "Record voice"], horizontal=True
)
if audio_source == "Upload file":
    audio_input = st.file_uploader(
        "Upload an audio file (WAV or FLAC)", type=["wav", "flac"]
    )
    audio_suffix = (
        Path(audio_input.name).suffix.lower() if audio_input else ".wav"
    )
    input_description = "uploaded audio"
else:
    audio_input = st.audio_input(
        "Record a voice clip", sample_rate=EVAL_SR
    )
    audio_suffix = ".wav"
    input_description = "recorded audio"

with st.sidebar:
    st.header("Settings")
    checkpoint_text = st.text_input(
        "Your codec checkpoint", "checkpoints/best.pt"
    )
    run_own = st.checkbox("Run my .ncodec model", value=True)
    run_dpcm = st.checkbox("Run custom DPCM", value=True)
    dpcm_entropy = st.selectbox(
        "DPCM residual coder", ["huffman", "deflate"],
        format_func=lambda value: (
            "Custom Huffman" if value == "huffman" else "DEFLATE (zlib)"
        ),
    )
    dpcm_bitrates = (
        [16, 32, 64, 128] if dpcm_entropy == "deflate"
        else [32, 64, 128]
    )
    dpcm_bitrate = st.selectbox(
        "DPCM target bitrate (kbps)",
        dpcm_bitrates,
        index=2 if dpcm_entropy == "deflate" else 1,
    )
    if dpcm_entropy == "huffman":
        st.caption(
            "Huffman measured about 21.3 kbps for a 16 kbps target on current "
            "clips, so 16 kbps is unavailable for this coder."
        )
    else:
        st.caption(
            "The 16 kbps target measured about 12.7 kbps actual on current "
            "clips, but with low SNR; listen to the result."
        )
    run_mp3 = st.checkbox("Run MP3", value=True)
    mp3_bitrates = st.multiselect(
        "MP3 bitrates",
        ["16k", "24k", "32k", "48k", "64k", "96k", "128k", "192k"],
        default=["32k"],
    )
    run_opus = st.checkbox("Run Opus", value=True)
    opus_bitrates = st.multiselect(
        "Opus bitrates",
        ["6k", "12k", "16k", "24k", "32k", "48k", "64k", "96k"],
        default=["16k"],
    )
    run_encodec = st.checkbox("Run Meta EnCodec", value=True)
    encodec_bandwidths = st.multiselect(
        "EnCodec bandwidths (kbps)", [1.5, 3.0, 6.0, 12.0, 24.0],
        default=[6.0, 12.0],
    )
    st.caption("STOI / PESQ appear if their optional packages are installed.")

specs, setup_errors = selected_codecs(
    run_own, checkpoint_text, run_dpcm, dpcm_bitrate, dpcm_entropy,
    run_mp3, mp3_bitrates,
    run_opus, opus_bitrates,
    run_encodec, encodec_bandwidths,
)

for error in setup_errors:
    st.sidebar.error(error)

neural_spec = next(
    (spec for spec in specs if spec["key"][0] == "neural"), None
)
if neural_spec:
    try:
        with st.spinner("Preloading your neural codec..."):
            neural_codec = neural_spec["factory"](*neural_spec["args"])
        st.sidebar.success(f"Your codec ready on {neural_codec.device}")
    except Exception as exc:
        st.sidebar.error(f"Your codec failed to preload: {exc}")

if not specs:
    st.info("Select at least one codec to compare.")

if not audio_input:
    if audio_source == "Record voice":
        st.info(
            "Record a voice clip to generate the comparison. "
            "Allow microphone access if your browser asks."
        )
    else:
        st.info("Upload a WAV or FLAC file to generate the comparison.")
else:
    audio_bytes = audio_input.getvalue()
    audio_key = hashlib.sha256(audio_bytes).hexdigest()
    if st.session_state.get("comparison_audio_key") != audio_key:
        st.session_state["comparison_audio_key"] = audio_key
        st.session_state["comparison_results"] = {}
        st.session_state["comparison_errors"] = {}
        st.session_state.pop("comparison_original", None)

    results = st.session_state.setdefault("comparison_results", {})
    errors = st.session_state.setdefault("comparison_errors", {})
    compare_clicked = st.button(
        "Run comparison",
        type="primary",
        disabled=not specs,
        help="Unchanged codec settings reuse their previous results.",
    )

    if compare_clicked:
        pending = [spec for spec in specs if spec["key"] not in results]
        if pending:
            original = st.session_state.get("comparison_original")
            if original is None:
                try:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        input_path = Path(temp_dir) / f"input{audio_suffix}"
                        input_path.write_bytes(audio_bytes)
                        original = load_audio(input_path, EVAL_SR).numpy()
                except (OSError, RuntimeError, ValueError) as exc:
                    st.error(f"Could not read the {input_description}: {exc}")
                    st.stop()
                st.session_state["comparison_original"] = original

            for spec in pending:
                try:
                    with st.spinner(f"Evaluating {spec['name']}..."):
                        codec = spec["factory"](*spec["args"])
                        row, decoded = evaluate_codec(codec, original, EVAL_SR)
                    results[spec["key"]] = {"row": row, "decoded": decoded}
                    errors.pop(spec["key"], None)
                except Exception as exc:
                    errors[spec["key"]] = str(exc)
        else:
            st.info("These codec settings already have results; reusing them.")

    for spec in specs:
        if spec["key"] in errors:
            st.warning(f"{spec['name']}: {errors[spec['key']]}")

    original = st.session_state.get("comparison_original")
    visible = [
        results[spec["key"]]
        for spec in specs if spec["key"] in results
    ]
    if original is not None:
        duration = len(original) / EVAL_SR
        st.write(
            f"**Duration:** {duration:.2f} s  |  "
            f"**Evaluated at:** {EVAL_SR:,} Hz mono"
        )

        rows = [item["row"] for item in visible]
        reconstructions = [("Original", original)] + [
            (item["row"]["Codec"], item["decoded"]) for item in visible
        ]
        if rows:
            st.subheader("Rate versus quality")
            plot_rate_distortion(rows)

            st.subheader("Metrics")
            st.dataframe(rows, width="stretch", hide_index=True)

            fields = list(dict.fromkeys(
                field for row in rows for field in row
            ))
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            st.download_button(
                "Download metrics CSV",
                buffer.getvalue(),
                file_name="codec_metrics.csv",
                mime="text/csv",
            )

        st.subheader("Spectrogram comparison")
        plot_spectrograms(reconstructions, EVAL_SR)

        st.subheader("Audio comparison")
        st.caption("Playback uses the unaligned codec output.")
        for name, audio in reconstructions:
            st.markdown(f"**{name}**")
            audio_bytes = io.BytesIO()
            sf.write(
                audio_bytes, audio[:len(original)], EVAL_SR,
                format="WAV", subtype="PCM_16",
            )
            st.audio(audio_bytes.getvalue(), format="audio/wav")

        st.caption(
            "DPCM, MP3, and Opus rates use actual payload sizes; EnCodec uses "
            "its configured nominal bandwidth. Neural bitstream rate is based "
            "on its stored payload; its entropy-bound rate is an estimate."
        )
    else:
        st.info("Press **Run comparison** to load the audio and start evaluation.")
