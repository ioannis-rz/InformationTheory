import argparse
import torch, numpy as np
from audiocodec.models.neural.model import NeuralAudioCodec
from audiocodec.audio_io import load_audio


def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint", required=True); p.add_argument("--input", required=True); a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(a.checkpoint, map_location=device, weights_only=False); c = state["config"]
    model = NeuralAudioCodec(tuple(c["channels"]), c["latent_dim"], c["num_quantizers"], c["codebook_size"]).to(device)
    model.load_state_dict(state["model_state_dict"]); model.eval()
    x = load_audio(a.input, c["sample_rate"])
    # Pad to a multiple of the model's total downsampling factor (16).
    padded = torch.nn.functional.pad(x, (0, (-len(x)) % 16))
    with torch.no_grad(): y, codes, _, _ = model(padded[None, None].to(device))
    y = y.squeeze().cpu().numpy()[:len(x)]; ref = x.numpy()
    mse = float(np.mean((ref-y)**2)); snr = 10*np.log10((np.mean(ref**2)+1e-12)/(mse+1e-12))
    frames = codes.shape[-1]; bits_frame = c["num_quantizers"] * int(np.ceil(np.log2(c["codebook_size"])))
    rate = bits_frame * frames / (len(x)/c["sample_rate"])
    print(f"Audio samples: {len(x)} | latent frames: {frames}")
    print(f"Estimated fixed-width index rate: {rate:.1f} bit/s ({rate/1000:.2f} kbps)")
    print(f"Waveform MSE: {mse:.8f} | SNR: {snr:.2f} dB")
    print("Rate excludes headers, padding, entropy coding and framing overhead.")


if __name__ == "__main__":
    main()
