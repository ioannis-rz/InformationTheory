# Local Neural Audio Codec (starter)

Compact, train-from-scratch SoundStream-inspired waveform codec for Windows + PyTorch CUDA.
Research prototype, not a production codec or standardized bitstream.

## Data
- Mono WAV, converted to 16 kHz during loading
- `data/train/**/*.wav`
- `data/validation/**/*.wav`
- Initial defaults: 1-second crops, batch size 4, 2 RVQ stages, 128 entries/codebook

## Setup (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Install a CUDA-enabled PyTorch build using the command recommended at
https://pytorch.org/get-started/locally/ for your Python/Windows setup.

Verify:
```powershell
python scripts/check_gpu.py
```

## Train
Put WAVs into `data/train` and `data/validation`:
```powershell
python scripts/train.py --epochs 30 --batch-size 4 --segment-seconds 1.0
```
If VRAM runs out, try batch size 2 or 0.5-second segments. Checkpoints go to `checkpoints/`.

## Reconstruct
```powershell
python scripts/reconstruct.py --checkpoint checkpoints/best.pt --input data/test/example.wav --output results/reconstructed.wav
```

## Encode/decode discrete indices
```powershell
python scripts/encode.py --checkpoint checkpoints/best.pt --input data/test/example.wav --output results/codes.npz
python scripts/decode.py --checkpoint checkpoints/best.pt --input results/codes.npz --output results/decoded.wav
```
NPZ is a convenient container for indices, NOT a packed or entropy-coded bitstream. Do not use its file size as codec bitrate.

## Evaluate
```powershell
python scripts/evaluate.py --checkpoint checkpoints/best.pt --input data/test/example.wav
```

## Research caveats
- Small baseline; no GAN/discriminator yet.
- Fixed-width theoretical rate is stages × log2(codebook size) bits per latent frame, plus framing/metadata.
- Keep test recordings separate from train and validation.

## Codec comparison (MP3 + prototype + optional EnCodec)

Put your **held-out evaluation clips** (not training audio) under `data/compare/`.
Supported extensions: `.wav`, `.flac`, `.ogg`. The script recursively finds clips,
converts them to mono, and uses the prototype's sample rate (16 kHz by default)
for the reference/MP3 comparison. It writes reconstructed WAVs and a CSV table.

### MP3 baseline

Install FFmpeg for Windows and make sure `ffmpeg.exe` is on PATH. Verify in PowerShell:

```powershell
ffmpeg -version
```

### Run comparison

After training the prototype and saving `checkpoints/best.pt`:

```powershell
python scripts/compare_codecs.py --input-dir data/compare --codecs mp3 neural --mp3-bitrates 64 96 128
```

Results are saved to `results/comparison/metrics.csv`, with reconstructed files under
`results/comparison/audio/`. Metrics include SNR, waveform MSE, log-spectral distance,
encode/decode wall time, and bitrate information.

### Optional pretrained EnCodec baseline

Install its package separately (it is deliberately not in the base requirements):

```powershell
pip install encodec
```

Then run:

```powershell
python scripts/compare_codecs.py --input-dir data/compare --codecs mp3 neural encodec --mp3-bitrates 64 96 128 --encodec-bandwidth 3.0
```

The script uses EnCodec's 24 kHz mono pretrained model and resamples the result back
to the comparison sample rate. EnCodec's bandwidth is reported as nominal model rate.

### Interpretation caveats

- Use evaluation clips that were not used to train or select the prototype.
- MP3's bitrate and compressed size are measured from the encoded file.
- The prototype currently estimates a fixed-width latent-index bitrate. Its NPZ index
  storage is not a true packed/entropy-coded audio bitstream, so do not compare NPZ
  file size to MP3 size as if both were finished codecs.
- EnCodec's target bandwidth is a nominal model setting, not measured container size.
- SNR and log-spectral distance are objective metrics, not a complete perceptual
  evaluation. Include listening tests and document the exact codec settings.
- Encode/decode times depend on hardware, software, file length, and warm-up; repeat
  runs before making strong latency claims.
