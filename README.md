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

WAV and AIFF targets up to 120 seconds are supported in standard mode. The rendered match has the input duration. The Windows launcher opens the settings dialog before the GUI.

## Recreation modes

In the settings dialog choose **Standard**, **1 — Split patches**, or **2 — Evolving crossfade**. The two temporal methods open a separate window so you can generate and listen to each output independently:

- **Split patches** searches for a patch per segment, then joins each rendered segment directly.
- **Evolving crossfade** searches overlapping segments and crossfades their renders to smooth transitions. It currently crossfades rendered audio; it does not interpolate synth gene controls.

Both temporal modes accept WAV files up to 120 seconds, use 8-second segments by default (adjustable from 1 to 30 seconds), and save a duration-matched `match_split.wav` or `match_evolving.wav` plus segment gene data in the selected output folder. Smaller chunks can follow changes more closely but mean more searches and longer processing. Generated patches are approximate and the engine is not an exact song or vocal transcription system.

The modes can also be started directly with `python temporal_genopatch.py split` or `python temporal_genopatch.py evolving`.

## Add audio to the training folder

Double-click `Import-Training-Audio.bat` to open the importer. Choose a WAV/AIFF file and select **Analyze and add to training folder**. It creates an estimated patch label and copies the audio and JSON sidecar into `training_audio/`. A waveform alone cannot reveal exact synth controls, so these labels are approximate rather than ground truth.

See [LONGFORM_MODE.md](LONGFORM_MODE.md) for additional details.
