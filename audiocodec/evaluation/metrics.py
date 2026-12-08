import numpy as np
from scipy.signal import stft

from audiocodec.evaluation.alignment import apply_delay, estimate_delay

PCM_BYTES_PER_SAMPLE = 2  # reference: 16-bit PCM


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


def log_spectral_distance(x, y, sr, floor_db=None):
    """Mean over frames of the RMS dB difference across frequency.

    floor_db=None keeps the original behaviour (a tiny epsilon before the
    log). With a number, both spectrograms are clamped floor_db below the
    reference's peak, so bands that are inaudible in both count as equal.
    """

    _, _, X = stft(x, fs=sr, nperseg=512, noverlap=384)
    _, _, Y = stft(y, fs=sr, nperseg=512, noverlap=384)

    db_x = 20 * np.log10(np.abs(X) + 1e-8)
    db_y = 20 * np.log10(np.abs(Y) + 1e-8)

    if floor_db is not None:
        floor = db_x.max() - floor_db
        db_x = np.maximum(db_x, floor)
        db_y = np.maximum(db_y, floor)

    return float(np.mean(np.sqrt(np.mean((db_x - db_y) ** 2, axis=0))))


def compute_metrics(reference, reconstructed, sr, lsd_floor_db=None,
                    perceptual=True):
    """Align the reconstruction to the reference, then measure it.

    Returns (metrics dict, aligned reconstruction)."""

    lag = estimate_delay(reference, reconstructed)
    x, y = apply_delay(reference, reconstructed, lag)

    noise_power = np.mean((x - y) ** 2) + 1e-12
    signal_power = np.mean(x ** 2) + 1e-12

    metrics = {
        "SNR (dB)": float(10 * np.log10(signal_power / noise_power)),
        "LSD (dB)": log_spectral_distance(x, y, sr, lsd_floor_db),
        "Delay (ms)": float(-lag / sr * 1000),
    }

    if perceptual:
        metrics.update(optional_perceptual(x, y, sr))

    return metrics, y


def pcm_compression_ratio(num_samples, size_bytes):
    """How many times smaller than 16-bit PCM of the same audio."""

    return num_samples * PCM_BYTES_PER_SAMPLE / max(size_bytes, 1)
