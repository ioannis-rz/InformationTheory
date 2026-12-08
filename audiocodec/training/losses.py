import torch
import torch.nn.functional as F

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
    commitment_weight=0.25
):
    wave = F.l1_loss(pred, target)
 
    spectral, sc, logmag = multi_resolution_stft_loss(pred, target)
 
    total = (
        waveform_weight * wave
        + stft_weight * spectral
        + codebook_loss
        + commitment_weight * commitment_loss
    )
 
    return total, {
        "waveform": wave.detach(),
        "spectral_convergence": sc.detach(),
        "log_magnitude": logmag.detach(),
        "codebook": codebook_loss.detach(),
        "commitment": commitment_loss.detach()
    }