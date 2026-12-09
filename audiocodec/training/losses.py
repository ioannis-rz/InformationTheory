import math

import torch
import torch.nn.functional as F

# (n_fft, hop, n_mels)
MEL_RESOLUTIONS = ((512, 128, 40), (1024, 256, 64), (2048, 512, 80))

_MEL_CACHE = {}


def _mel_filterbank(sample_rate, n_fft, n_mels, device, dtype):
    """HTK-style triangular mel filterbank, [n_mels, n_fft // 2 + 1].

    Pure torch, so no torchaudio dependency."""

    key = (sample_rate, n_fft, n_mels, str(device), dtype)

    if key not in _MEL_CACHE:
        def hz_to_mel(f):
            return 2595.0 * math.log10(1.0 + f / 700.0)

        mel_points = torch.linspace(
            hz_to_mel(0.0), hz_to_mel(sample_rate / 2), n_mels + 2
        )
        hz_points = 700.0 * (10 ** (mel_points / 2595.0) - 1.0)
        freqs = torch.linspace(0.0, sample_rate / 2, n_fft // 2 + 1)

        lower = hz_points[:-2, None]
        center = hz_points[1:-1, None]
        upper = hz_points[2:, None]

        rising = (freqs[None, :] - lower) / (center - lower)
        falling = (upper - freqs[None, :]) / (upper - center)

        fb = torch.clamp(torch.minimum(rising, falling), min=0.0)

        _MEL_CACHE[key] = fb.to(device=device, dtype=dtype)

    return _MEL_CACHE[key]


def multi_resolution_mel_loss(pred, target, sample_rate=16000,
                              resolutions=MEL_RESOLUTIONS):
    """Mean L1 distance between log-mel magnitude spectrograms."""

    total = pred.new_tensor(0.0)

    for n_fft, hop, n_mels in resolutions:
        window = torch.hann_window(
            n_fft, device=pred.device, dtype=pred.dtype
        )
        fb = _mel_filterbank(
            sample_rate, n_fft, n_mels, pred.device, pred.dtype
        )

        mels = []

        for x in (pred, target):
            spec = torch.stft(
                x.squeeze(1),
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=window,
                return_complex=True
            ).abs()                         # [B, F, T]

            mels.append(torch.log(torch.matmul(fb, spec).clamp_min(1e-5)))

        total = total + F.l1_loss(mels[0], mels[1])

    return total / len(resolutions)


def multi_resolution_stft_loss(
    pred,
    target,
    resolutions=((256, 64, 256), (512, 128, 512), (1024, 256, 1024))
):
    spectral_convergence = pred.new_tensor(0.0)
    log_magnitude = pred.new_tensor(0.0)

    for n_fft, hop, win in resolutions:
        window = torch.hann_window(
            win,
            device=pred.device,
            dtype=pred.dtype
        )

        p = torch.stft(
            pred.squeeze(1),
            n_fft=n_fft,
            hop_length=hop,
            win_length=win,
            window=window,
            return_complex=True
        )

        t = torch.stft(
            target.squeeze(1),
            n_fft=n_fft,
            hop_length=hop,
            win_length=win,
            window=window,
            return_complex=True
        )

        pm, tm = p.abs(), t.abs()

        sc = torch.linalg.vector_norm(tm - pm) / (
            torch.linalg.vector_norm(tm) + 1e-8
        )

        logmag = F.l1_loss(
            torch.log(pm + 1e-7),
            torch.log(tm + 1e-7)
        )

        spectral_convergence = spectral_convergence + sc
        log_magnitude = log_magnitude + logmag

    spectral_convergence = spectral_convergence / len(resolutions)
    log_magnitude = log_magnitude / len(resolutions)

    total = spectral_convergence + log_magnitude

    return total, spectral_convergence, log_magnitude


def codec_loss(
    pred,
    target,
    codebook_loss,
    commitment_loss,
    waveform_weight=1.0,
    stft_weight=1.0,
    commitment_weight=0.25,
    mel_weight=0.0,
    sample_rate=16000
):
    wave = F.l1_loss(pred, target)

    spectral, sc, logmag = multi_resolution_stft_loss(pred, target)

    total = (
        waveform_weight * wave
        + stft_weight * spectral
        + codebook_loss
        + commitment_weight * commitment_loss
    )

    if mel_weight > 0:
        mel = multi_resolution_mel_loss(pred, target, sample_rate)
        total = total + mel_weight * mel
    else:
        mel = pred.new_tensor(0.0)

    return total, {
        "waveform": wave.detach(),
        "spectral_convergence": sc.detach(),
        "log_magnitude": logmag.detach(),
        "codebook": codebook_loss.detach(),
        "commitment": commitment_loss.detach(),
        "mel": mel.detach()
    }
