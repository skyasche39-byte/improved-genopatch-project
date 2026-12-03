# PyTorch log-mel model and evolutionary fine-tuner

An optional PyTorch pipeline now lives in `torch_audio_pipeline.py`. It leaves the existing Genopatch synth and 240 normalized gene layout intact.

## Install and train

Install dependencies with `python -m pip install -r requirements.txt`. PyTorch will automatically select CUDA when the installed build and GPU support it, Apple MPS when available, or CPU otherwise. For GPU support, install the PyTorch build appropriate for your platform from the official PyTorch installation selector before installing the remaining requirements.

Train the CNN using valid WAV/AIFF + 240-gene sidecar pairs in `training_audio/`, augmented by 128 synthetic synth examples:

```bash
python torch_audio_pipeline.py train --synthetic-examples 128 --epochs 30 --device auto
```

The checkpoint is saved to `out/patchnet_torch.pt`. Dataset sidecars must contain `genes` with exactly 240 finite values in [0, 1]. Audio-only importer labels are estimates, not ground truth. If no labeled files are present, synthetic examples are used.

## Generate a match

```bash
python torch_audio_pipeline.py match path/to/input.wav --generations 40 --population 8 --device auto
```

The pipeline extracts normalized log-mel spectrograms and an RMS envelope, predicts an initial 240-gene patch with a small batched CNN, then starts a (1 + lambda) Evolution Strategy from that parent. It mutates genes with decaying Gaussian noise, clips them to their original normalized [0, 1] scale, renders with the existing long-form synth, and scores with a multi-scale spectral loss. The best patch is written as `out/torch_match_patch.json`, and the duration-matched render is `out/torch_match.wav`.

The existing standard and temporal runners remain available and unchanged. CNN quality depends on paired data; the model is an initialization and the evolutionary search performs target-specific refinement. The synth's existing parameter names/ranges are not redefined.
