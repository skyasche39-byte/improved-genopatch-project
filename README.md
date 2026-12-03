# Genopatch Engine

A local, CPU-based audio-to-synth-patch matching project. The long-form runner analyzes audio and evolves a layered synthesizer patch; it does not use cloud APIs or external wavetables.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Usage

Double-click `Run-Genopatch.bat`, or run the long-form CLI:

```bash
python run_longform.py --cli path/to/reference.wav
python run_longform.py --cli --self-test
```

WAV and AIFF targets up to 120 seconds are supported. The rendered match keeps the input's duration, within output sample rounding. The Windows launcher opens the settings dialog before the GUI.

## Add audio to the training folder

Double-click `Import-Training-Audio.bat` to open the audio importer. Choose a WAV/AIFF file and select **Analyze and add to training folder**. The importer runs Genopatch's patch search, then places a copy of the audio and a matching JSON sidecar in `training_audio/`. It validates that the sidecar has 240 normalized gene values, which is the format used by the training runner.

The genes are **estimated labels**, not ground truth: a waveform alone does not say which synth controls produced it. The importer searches for a patch that matches the recording, and the audio-plus-estimated-patch pair can be used as a pseudo-labeled training example. It does not convert arbitrary audio into exact original stems or instrument settings. If a filename already exists in the training folder, the importer adds a numbered copy rather than overwriting it.

## Runtime controls

`run_longform.py` defaults to 16 synthetic training examples, 2 epochs, and one neural proposal to keep CPU training fast. The settings dialog exposes the genetic search and training controls; increasing them can improve search quality but takes longer. Audio matches are approximate: the engine uses a static layered synth patch and does not perform note transcription or exact full-song reconstruction.

See [LONGFORM_MODE.md](LONGFORM_MODE.md) for supported formats, training examples, and limitations.
