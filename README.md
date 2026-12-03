# Genopatch Engine

A local audio-to-synth-patch matching project. Install dependencies with `python -m pip install -r requirements.txt`.

## Existing runners

```bash
python run_longform.py --cli path/to/reference.wav
python run_longform.py --cli --self-test
```

WAV/AIFF inputs up to 120 seconds are supported. Standard mode fits one static layered patch. The settings dialog offers split patches, evolving crossfades, and the PyTorch + Genetic Hybrid mode.

## PyTorch + Genetic Hybrid long-form mode

Run `Run-Genopatch.bat` (or `python run_longform.py`) and select **3 — PyTorch + Genetic Hybrid** in the audio recreation mode settings. Choose a WAV and segment length. The first hybrid run automatically trains and saves a starter model at `out/patchnet_torch.pt` if no checkpoint exists. Each segment then uses the log-mel CNN for an initial 240-gene prediction and refines that candidate with the existing synth and a (1 + lambda) evolutionary search scored by multi-scale spectral loss. Neighboring segment renders are crossfaded and the final output preserves the input duration.

The first run can take a while because it creates the model and performs per-segment search. Shorter clips and longer segments require fewer searches. Output files are `out/match_hybrid.wav` and `out/patches_hybrid.json` (or the chosen destination).

The standalone model commands remain available:

```bash
python torch_audio_pipeline.py train --device auto
python torch_audio_pipeline.py match path/to/reference.wav --device auto
```

The existing 240 normalized gene layout, parameter names/ranges, and synth renderer are unchanged. Device selection automatically prefers CUDA, Apple MPS, then CPU for PyTorch. Synth rendering and genetic search remain CPU-side.
