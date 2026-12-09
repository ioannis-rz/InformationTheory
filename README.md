# Audio Codec Comparison Project

Compare a custom predictive DPCM codec, a train-from-scratch
SoundStream-inspired neural codec, and conventional codecs. The neural model
is a research prototype, not a production codec or standardized bitstream.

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

## Custom DPCM codec

The project includes a simple first-order differential pulse-code modulation
(DPCM) codec. For each block, it stores the first sample, predicts each later
sample from the previous reconstructed sample, then quantizes and packs the
prediction residuals. A scale is stored per block and chosen from that block's
largest adjacent-sample change. This makes the implementation self-contained
and exposes the rate-versus-quality tradeoff through a target bitrate.

Compare it with MP3 without loading or running the neural model:

```powershell
python scripts/evaluate.py --input-dir data/compare --codecs dpcm mp3 --dpcm-entropy deflate --dpcm-bitrate 16 --mp3-bitrates 16 24 32 --save-audio
```

`--dpcm-bitrate` is the requested rate in kbps (default 64); the encoder tests
its supported quantizer widths and chooses the packed result closest to that
target. Choose `--dpcm-entropy huffman` (the default, a custom canonical
Huffman implementation) or `--dpcm-entropy deflate` (Python's standard-library
zlib). The separate `audiocodec/models/dpcm_entropy.py` module implements both,
and the bitstream identifies which decoder to use. The reported rate measures
the entire payload, including the header and per-block scale and seed values.
Actual rates depend on the clip. On the two current comparison clips, Huffman
produced about 21.3 kbps for a 16 kbps target, while DEFLATE produced about
12.7 kbps. DEFLATE's 16 kbps setting also had low SNR on those clips, so listen
to the reconstruction before treating that rate as useful quality. The app
offers 16 kbps only for DEFLATE; other targets are 32, 64, and 128 kbps. The
CLI rejects a 16 kbps Huffman request.

## Research caveats
- Small baseline; no GAN/discriminator yet.
- Fixed-width theoretical rate is stages × log2(codebook size) bits per latent frame, plus framing/metadata.
- Keep test recordings separate from train and validation.

## External codec comparison (MP3, Opus, neural prototype + optional EnCodec)

### Interactive Streamlit app

Run the app with `streamlit run codec_comparison_app.py`. Choose **Upload file**
to compare a WAV or FLAC clip, or **Record voice** to capture a voice clip
through your browser's microphone and run the same codec comparison. The
recording is evaluated at 16 kHz mono and is not saved to the project. Allow
microphone access when prompted. Use a held-out recording for testing rather
than audio used to train or select the codec.

Put your **held-out evaluation clips** (not training audio) under `data/compare/`.
Supported extensions: `.wav`, `.flac`, `.ogg`. The script recursively finds clips,
converts them to mono, and evaluates at the prototype's sample rate (16 kHz by
default). Use `--save-audio` to write reconstructed WAVs; the interactive app
lets you download its metrics as a CSV.

### MP3 and Opus baselines

Install FFmpeg for Windows with the `libmp3lame` and `libopus` encoders, and
make sure `ffmpeg.exe` is on PATH. Verify in PowerShell:

```powershell
ffmpeg -version
```

### Run comparison

After training the prototype and saving `checkpoints/best.pt`:

```powershell
python scripts/evaluate.py --input-dir data/compare --codecs mp3 opus neural --mp3-bitrates 64 96 128 --opus-bitrates 16 24 32
```

MP3 and Opus rates are measured from their encoded files (Opus uses Ogg
containers); FFmpeg must include the corresponding encoders. Adjust Opus rates
with `--opus-bitrates` or select them in the interactive app.

The CLI prints per-clip metrics and a summary table. With `--save-audio`,
reconstructed files are written under `results/comparison/audio/`. Metrics
include SNR, waveform MSE, log-spectral distance, encode/decode wall time,
and bitrate information.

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
- MP3's bitrate and compressed size are measured from its encoded file.
- In this script, the neural prototype's rate is estimated from fixed-width
  latent indices; use `scripts/evaluate.py` to compare DPCM and to measure the
  packed neural bitstream through the shared codec interface.
- EnCodec's rate is its configured nominal bandwidth.
- The NPZ files used by the encode/decode utility are convenient index containers,
  not the packed neural `.ncodec` bitstream used by the codec comparison.
- EnCodec's target bandwidth is a nominal model setting, not measured container size.
- SNR and log-spectral distance are objective metrics, not a complete perceptual
  evaluation. Include listening tests and document the exact codec settings.
- Encode/decode times depend on hardware, software, file length, and warm-up; repeat
  runs before making strong latency claims.
