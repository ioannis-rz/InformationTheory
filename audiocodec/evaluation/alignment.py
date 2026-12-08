import numpy as np
from scipy.signal import correlate

MAX_LAG = 4096  # samples searched when aligning codec delay


def estimate_delay(reference, reconstructed, max_lag=MAX_LAG):
    """Return the lag L (samples) at which the reconstruction best matches
    the reference. L < 0 means the reconstruction is delayed by -L samples
    (typical for MP3 encoder + decoder delay)."""

    if min(len(reference), len(reconstructed)) == 0:
        raise ValueError("Audio is empty.")

    corr = correlate(reference, reconstructed, mode="full", method="fft")
    lags = np.arange(-(len(reconstructed) - 1), len(reference))

    mask = np.abs(lags) <= max_lag

    return int(lags[mask][np.argmax(corr[mask])])


def apply_delay(reference, reconstructed, lag):
    """Shift the reconstruction by lag and trim both to a common length."""

    if lag <= 0:
        rec = reconstructed[-lag:]
    else:
        rec = np.concatenate([np.zeros(lag, dtype=np.float32), reconstructed])

    n = min(len(reference), len(rec))

    return reference[:n], rec[:n]
