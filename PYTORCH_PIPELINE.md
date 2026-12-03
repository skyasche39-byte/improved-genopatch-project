# PyTorch Pipeline

## Windows quick setup

1. Run `Install-Python.bat` if Python is not installed.
2. Run `Run-PyTorch-Pipeline.bat train --synthetic-examples 128 --epochs 30 --device auto`.
3. Run `Run-PyTorch-Pipeline.bat match C:\path\to\audio.wav --device auto --generations 40 --population 8`.

`requirements.txt` installs PyTorch and the existing NumPy/SciPy/Pygame dependencies. The pipeline automatically chooses CUDA, Apple MPS, or CPU based on what your installed PyTorch build supports.

The Windows launcher passes every argument directly to `torch_audio_pipeline.py`. There is no separate manual environment setup.
