from math import gcd

import numpy as np
from scipy.signal import resample_poly

from audiocodec.Base import Codec, EncodedAudio, check_audio

SUPPORTED_BANDWIDTHS = (1.5, 3.0, 6.0, 12.0, 24.0)


def _resample(audio, source_sr, target_sr):
    if source_sr == target_sr:
        return audio.astype(np.float32)

    g = gcd(source_sr, target_sr)

    return resample_poly(
        audio, target_sr // g, source_sr // g
    ).astype(np.float32)


class EncodecCodec(Codec):
    """Meta's pretrained 24 kHz mono EnCodec.

    There is no real bitstream here: the codes stay in memory in
    EncodedAudio.state, and the reported rate is the configured bandwidth
    (nominal), not a measured file size.
    """

    family = "EnCodec"

    # One model per device, shared by every bandwidth setting.
    _models = {}

    def __init__(self, bandwidth=6.0, device=None):
        if float(bandwidth) not in SUPPORTED_BANDWIDTHS:
            raise ValueError(
                f"EnCodec bandwidth must be one of {SUPPORTED_BANDWIDTHS}."
            )

        self.bandwidth = float(bandwidth)
        self.name = f"EnCodec ({self.bandwidth:g} kbps)"
        self._device = device

    def _load(self):
        try:
            import torch
            from encodec import EncodecModel
        except ImportError as exc:
            raise RuntimeError(
                "EnCodec is not installed. Install it with: pip install encodec"
            ) from exc

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")

        if device not in EncodecCodec._models:
            model = EncodecModel.encodec_model_24khz().to(device)
            model.eval()
            EncodecCodec._models[device] = model

        return EncodecCodec._models[device], device

    @property
    def device(self):
        return self._load()[1]

    def warmup(self):
        import torch

        model, device = self._load()
        model.set_target_bandwidth(self.bandwidth)

        dummy = torch.zeros(1, 1, model.sample_rate, device=device)

        with torch.inference_mode():
            model.decode(model.encode(dummy))

    def encode(self, audio, sample_rate):
        import torch
        from encodec.utils import convert_audio

        audio = check_audio(audio)
        model, device = self._load()

        model.set_target_bandwidth(self.bandwidth)

        wav = torch.from_numpy(audio).float()[None, None, :]
        wav = convert_audio(
            wav, sample_rate, model.sample_rate, model.channels
        ).to(device)

        with torch.inference_mode():
            frames = model.encode(wav)

        if device == "cuda":
            torch.cuda.synchronize()

        return EncodedAudio(
            sample_rate,
            len(audio),
            nominal_kbps=self.bandwidth,
            state=frames,
        )

    def decode(self, encoded):
        import torch

        model, _ = self._load()

        with torch.inference_mode():
            decoded = model.decode(encoded.state)

        out = decoded[0, 0].detach().cpu().numpy()

        # Return at the sample rate of the original input.
        return _resample(out, model.sample_rate, encoded.sample_rate), encoded.sample_rate
