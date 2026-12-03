# Long-form, five-layer mode

The long-form runner accepts up to 120 seconds of audio, analyzes evenly spaced windows, and controls five layered 48-gene synth voices (240 normalized values). Standard mode fits one static patch for the entire reference; its match file duration follows the input but its sound does not track arbitrary note-by-note changes.

## Temporal recreation options

The settings dialog in `run_longform.py` includes:

1. **Split patches** — analyze and fit a patch to each segment, then join segment renders directly.
2. **Evolving crossfade** — fit overlapping segments and crossfade their rendered audio to make transitions smoother.

These modes run in `temporal_genopatch.py` and save separate `match_split.wav` or `match_evolving.wav` outputs with a JSON file listing each segment's genes. Select either mode and rerun the input to compare. The default segment size is 8 seconds; adjust it in the mode window. Smaller segments may follow musical changes more closely but require more searches. Evolving mode currently crossfades audio outputs rather than interpolating gene parameters.

Temporal mode currently accepts WAV input, up to 120 seconds. Searches are performed per segment and can take substantial CPU time. The result remains a synthesizer approximation, not exact transcription or source separation.

For supervised examples, place audio and a JSON sidecar in `training_audio/`; the JSON must contain a `genes` list (or be a JSON list) of exactly 240 values in [0, 1].
