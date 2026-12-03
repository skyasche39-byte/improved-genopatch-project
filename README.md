# Genopatch Engine

A local, CPU-based audio-to-synth-patch matching project. Install dependencies with `python -m pip install -r requirements.txt`.

## Existing runners

```bash
python run_longform.py --cli path/to/reference.wav
python run_longform.py --cli --self-test
```

WAV/AIFF inputs up to 120 seconds are supported. Standard mode fits one static layered patch; the settings dialog also offers split and evolving temporal approximations.

## Optional PyTorch pipeline

The new PyTorch CNN and evolutionary tuner are documented in [PYTORCH_PIPELINE.md](PYTORCH_PIPELINE.md). Train a log-mel model and generate a fine-tuned match:

```bash
python torch_audio_pipeline.py train --device auto
python torch_audio_pipeline.py match path/to/reference.wav --device auto
```

It preserves the existing 240 normalized gene outputs and synth renderer. Device selection automatically prefers CUDA, then Apple MPS, then CPU. The output is an approximation, not exact transcription.
