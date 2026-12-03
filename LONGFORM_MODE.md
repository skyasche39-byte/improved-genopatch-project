# Long-form, five-layer mode

The default launcher starts `run_longform.py`, which uses the long-form runner in `longform_genopatch.py`:

- accepts WAV/AIFF target audio up to **120 seconds** and rejects longer files;
- analyzes up to 48 evenly spaced short windows from a long clip;
- preserves the reference duration when rendering the match (for example, a 9-second input produces a 9-second render, subject to one output sample of rounding);
- controls five layered 48-gene synth voices with a 240-value genome;
- uses a compact neural proposal network and genetic search; and
- reads optional supervised examples from `training_audio/` when audio has a matching JSON sidecar with all 240 normalized genes.

Run from a terminal with `python longform_genopatch.py --cli path/to/reference.wav`. Use `python longform_genopatch.py --cli --self-test` to try the built-in demo. The GUI's **Load WAV** button accepts files up to 120 seconds as well.

## Import audio with the GUI

Run `Import-Training-Audio.bat` on Windows, or `python training_audio_importer.py` from a terminal. Choose a WAV/AIFF audio file and click **Analyze and add to training folder**. The tool runs the Genopatch patch search, validates the resulting 240 normalized genes, and copies the audio plus a matching `.json` sidecar into `training_audio/`. Existing names are kept; a number is added when needed to avoid overwriting.

These are estimated/pseudo-labels: audio alone cannot determine the exact synthesizer settings that created it. The search finds a patch that approximates the audio, and saves that estimated patch as the label. For true supervised labels, use audio rendered from a known Genopatch patch and its actual gene values.

## Faster training and quality

`run_longform.py` selects fast defaults (16 synthetic examples, 2 epochs, one neural ensemble member) so startup training stays short on ordinary CPUs. Increase the training examples, epochs, and search settings in the settings dialog or CLI when you can trade longer runtime for a more thoroughly trained proposal/search. The compact MLP reduces per-epoch matrix work compared with the former wider/deeper network. A model trained from random synthetic patches is still limited; paired audio and gene labels are needed for meaningful supervised learning from real examples.

## Limitations

The synthesizer renders one static layered patch for the duration of a render. It can match broad timbral/spectral characteristics, but it does not transcribe notes or recreate arbitrary changing arrangements, vocals, or full songs exactly. Length preservation means the generated WAV has the same duration as the input; it does not imply sample-by-sample waveform reconstruction.

For supervised examples, put `name.wav` and `name.json` in `training_audio/`; the JSON must contain a `genes` list (or be a JSON list) of exactly 240 values in [0, 1]. Audio files longer than 120 seconds are rejected.
