import argparse
from pathlib import Path
import torch
import soundfile as sf

from audiocodec.models.neural.model import NeuralAudioCodec
from audiocodec.audio_io import load_audio


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True); p.add_argument("--input", required=True); p.add_argument("--output", required=True)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(a.checkpoint, map_location=device, weights_only=False); c = state["config"]
    model = NeuralAudioCodec(tuple(c["channels"]), c["latent_dim"], c["num_quantizers"], c["codebook_size"]).to(device)
    model.load_state_dict(state["model_state_dict"]); model.eval()
    x = load_audio(a.input, c["sample_rate"]).unsqueeze(0).unsqueeze(0).to(device)
    chunk = int(c["sample_rate"] * c["segment_seconds"]); parts = []
    with torch.no_grad():
        for start in range(0, x.shape[-1], chunk):
            part = x[..., start:start+chunk]
            valid = part.shape[-1]
            if valid < chunk: part = torch.nn.functional.pad(part, (0, chunk-valid))
            y, _, _, _ = model(part); parts.append(y[..., :valid].squeeze().cpu())
    out = torch.cat(parts).numpy().clip(-1, 1)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True); sf.write(a.output, out, c["sample_rate"])
    print("Wrote:", a.output)


if __name__ == "__main__":
    main()
