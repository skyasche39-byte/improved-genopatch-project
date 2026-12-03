"""Generate segmented Genopatch matches, including a PyTorch/GA hybrid mode."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

APP_DIR = Path(__file__).resolve().parent
RUNNER = APP_DIR / "longform_genopatch.py"
MAX_SECONDS = 120.0
DEFAULT_SEGMENT_SECONDS = 8.0
DEFAULT_CROSSFADE_SECONDS = 0.35
TORCH_MODEL = APP_DIR / "out" / "patchnet_torch.pt"


def _float_audio(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data)
    if np.issubdtype(data.dtype, np.integer):
        limits = np.iinfo(data.dtype)
        data = data.astype(np.float32) / max(abs(limits.min), limits.max)
    else:
        data = data.astype(np.float32)
    if data.ndim == 1:
        data = data[:, None]
    return data


def _read_match(path: Path, output_sr: int) -> np.ndarray:
    sr, samples = wavfile.read(str(path))
    samples = _float_audio(samples)
    if int(sr) != output_sr:
        from math import gcd
        divisor = gcd(int(sr), int(output_sr))
        samples = resample_poly(samples, output_sr // divisor, int(sr) // divisor, axis=0).astype(np.float32)
    return samples


def _match_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    if audio.shape[1] == channels:
        return audio
    if audio.shape[1] == 1:
        return np.repeat(audio, channels, axis=1)
    if channels == 1:
        return np.mean(audio, axis=1, keepdims=True)
    if audio.shape[1] > channels:
        return audio[:, :channels]
    return np.pad(audio, ((0, 0), (0, channels - audio.shape[1])))


def _fit_length(audio: np.ndarray, frames: int) -> np.ndarray:
    if len(audio) >= frames:
        return audio[:frames]
    return np.pad(audio, ((0, frames - len(audio)), (0, 0)))


def _combine(parts: list[np.ndarray], mode: str, fade_frames: int) -> np.ndarray:
    if not parts:
        raise ValueError("No segment renders were produced.")
    result = parts[0]
    for next_part in parts[1:]:
        if mode in {"evolving", "hybrid"}:
            fade = min(fade_frames, len(result) // 2, len(next_part) // 2)
            if fade > 0:
                ramp = np.linspace(0.0, 1.0, fade, endpoint=True, dtype=np.float32)[:, None]
                result = np.concatenate((result[:-fade], result[-fade:] * (1.0 - ramp) + next_part[:fade] * ramp, next_part[fade:]), axis=0)
                continue
        result = np.concatenate((result, next_part), axis=0)
    return result


def _segment_plan(total_frames: int, sample_rate: int, segment_seconds: float, mode: str):
    if not np.isfinite(segment_seconds) or not 1.0 <= segment_seconds <= 30.0:
        raise ValueError("Segment length must be between 1 and 30 seconds.")
    segment_frames = max(1, round(segment_seconds * sample_rate))
    fade_frames = round(DEFAULT_CROSSFADE_SECONDS * sample_rate) if mode in {"evolving", "hybrid"} else 0
    hop = max(1, segment_frames - fade_frames) if fade_frames else segment_frames
    return list(range(0, total_frames, hop)), segment_frames, fade_frames


def _save_result(source: Path, mode: str, output_dir: Path, duration: float, output_sr: int,
                 rendered: list[np.ndarray], patch_records: list[dict], fade_frames: int, log):
    combined = _combine(rendered, mode, fade_frames)
    expected_total = max(1, round(duration * output_sr))
    combined = _fit_length(combined, expected_total)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "hybrid" if mode == "hybrid" else mode
    audio_path = output_dir / f"match_{suffix}.wav"
    metadata_path = output_dir / f"patches_{suffix}.json"
    wavfile.write(str(audio_path), output_sr, np.clip(combined, -1.0, 1.0).astype(np.float32))
    note = (
        "Each segment starts from a PyTorch log-mel CNN prediction and is refined with an evolutionary search scored by multi-scale spectral loss; neighboring renders are crossfaded."
        if mode == "hybrid" else
        "Each segment patch is an approximate fit; evolving mode crossfades segment renders rather than interpolating synth controls."
    )
    metadata_path.write_text(json.dumps({
        "mode": mode,
        "source_audio": source.name,
        "duration_seconds": duration,
        "sample_rate": output_sr,
        "segments": patch_records,
        "note": note,
    }, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {audio_path} ({len(combined) / output_sr:.3f}s)")
    log(f"Saved segment patch data {metadata_path}")
    return audio_path


def _generate_hybrid(source: Path, output_dir: Path, segment_seconds: float, log):
    """Use a PyTorch CNN proposal followed by evolutionary refinement per segment."""
    import torch_audio_pipeline as hybrid

    source_sr, raw = wavfile.read(str(source))
    if raw.ndim not in {1, 2} or not len(raw):
        raise ValueError("The selected WAV is empty or has an unsupported channel layout.")
    duration = len(raw) / int(source_sr)
    if duration > MAX_SECONDS:
        raise ValueError(f"Audio is {duration:.1f}s; maximum supported length is {MAX_SECONDS:.0f}s.")
    starts, segment_frames, _ = _segment_plan(len(raw), int(source_sr), segment_seconds, "hybrid")
    if not TORCH_MODEL.is_file():
        log("No PyTorch checkpoint found; creating a starter model. This first run can take several minutes.")
        hybrid.train_model(
            APP_DIR / "training_audio", TORCH_MODEL,
            synthetic_examples=32, epochs=5, batch_size=8,
            device_name="auto", log=log,
        )

    mono = _float_audio(raw).mean(axis=1)
    output_sr = int(hybrid.engine.SR_RENDER)
    synth = hybrid._make_synth()
    rendered: list[np.ndarray] = []
    patch_records: list[dict] = []
    for index, start in enumerate(starts, start=1):
        end = min(start + segment_frames, len(raw))
        if end <= start:
            continue
        target = mono[start:end]
        log(f"Hybrid fitting segment {index}/{len(starts)} ({len(target) / source_sr:.1f}s)…")
        initial = hybrid.predict_genes(target, int(source_sr), TORCH_MODEL, "auto")
        genes, audio, loss = hybrid.tune_genes(
            target, int(source_sr), initial, synth,
            generations=8, population=4, device_name="auto", log=log,
        )
        expected = max(1, round((end - start) * output_sr / source_sr))
        audio = audio[:expected] if len(audio) >= expected else np.pad(audio, (0, expected - len(audio)))
        rendered.append(audio.astype(np.float32)[:, None])
        patch_records.append({
            "start_seconds": start / source_sr,
            "end_seconds": end / source_sr,
            "genes": genes.tolist(),
            "spectral_loss": float(loss),
            "initializer": "PyTorch log-mel CNN",
            "refiner": "evolutionary search",
        })
    return _save_result(
        source, "hybrid", output_dir, duration, output_sr, rendered, patch_records,
        round(DEFAULT_CROSSFADE_SECONDS * output_sr), log,
    )


def generate(source: Path, mode: str, output_dir: Path, segment_seconds: float, log):
    if mode not in {"split", "evolving", "hybrid"}:
        raise ValueError("Mode must be 'split', 'evolving', or 'hybrid'.")
    if mode == "hybrid":
        return _generate_hybrid(source, output_dir, segment_seconds, log)
    if not RUNNER.is_file():
        raise FileNotFoundError(f"Missing {RUNNER.name}; put this script beside the project runner.")
    source_sr, raw = wavfile.read(str(source))
    if raw.ndim not in {1, 2} or not len(raw):
        raise ValueError("The selected WAV is empty or has an unsupported channel layout.")
    total_frames = len(raw)
    duration = total_frames / int(source_sr)
    if duration > MAX_SECONDS:
        raise ValueError(f"Audio is {duration:.1f}s; maximum supported length is {MAX_SECONDS:.0f}s.")
    starts, segment_frames, fade_frames = _segment_plan(total_frames, int(source_sr), segment_seconds, mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    patch_records = []
    output_sr = None
    out_channels = 2

    with tempfile.TemporaryDirectory(prefix="genopatch-temporal-") as temp_name:
        temp_root = Path(temp_name)
        for index, start in enumerate(starts, start=1):
            end = min(start + segment_frames, total_frames)
            if end <= start:
                continue
            segment_path = temp_root / f"segment_{index:03d}.wav"
            wavfile.write(str(segment_path), int(source_sr), raw[start:end])
            segment_out = temp_root / f"result_{index:03d}"
            segment_out.mkdir()
            command = [
                sys.executable, str(RUNNER), "--cli", str(segment_path), "--out-dir", str(segment_out),
                "--generations", "2", "--branches", "2", "--population", "4",
                "--train-size", "16", "--train-epochs", "2",
            ]
            log(f"Fitting segment {index}/{len(starts)} ({(end - start) / source_sr:.1f}s)…")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(
                command, cwd=APP_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", bufsize=1, env=env,
            )
            assert process.stdout is not None
            for line in process.stdout:
                if line.strip():
                    log(line.rstrip())
            result = process.wait()
            if result:
                raise RuntimeError(f"Segment {index} search failed with exit status {result}.")
            match_path = segment_out / "match.wav"
            patch_path = segment_out / "best_patch.json"
            if not match_path.is_file() or not patch_path.is_file():
                raise RuntimeError(f"Segment {index} did not create match.wav and best_patch.json.")
            match_sr, _ = wavfile.read(str(match_path))
            output_sr = int(match_sr) if output_sr is None else output_sr
            match = _read_match(match_path, output_sr)
            if not rendered:
                out_channels = match.shape[1]
            match = _match_channels(match, out_channels)
            expected = max(1, round((end - start) * output_sr / source_sr))
            rendered.append(_fit_length(match, expected))
            patch = json.loads(patch_path.read_text(encoding="utf-8"))
            patch_records.append({"start_seconds": start / source_sr, "end_seconds": end / source_sr, "genes": patch.get("genes", [])})

    if output_sr is None:
        raise RuntimeError("No audio segments were rendered.")
    return _save_result(
        source, mode, output_dir, duration, output_sr, rendered, patch_records,
        round(DEFAULT_CROSSFADE_SECONDS * output_sr) if mode == "evolving" else 0, log,
    )


class TemporalWindow:
    def __init__(self, root: tk.Tk, mode: str):
        self.root = root
        self.mode = mode
        self.source: Path | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        labels = {"split": "Split patches", "evolving": "Evolving patches", "hybrid": "PyTorch + Genetic Hybrid"}
        root.title("Genopatch — " + labels.get(mode, "Long-form"))
        root.geometry("720x500")
        root.minsize(580, 400)
        body = ttk.Frame(root, padding=16)
        body.pack(fill="both", expand=True)
        titles = {"split": "1 — Split patches", "evolving": "2 — Evolving crossfade", "hybrid": "3 — PyTorch + genetic hybrid"}
        ttk.Label(body, text=titles.get(mode, "Long-form"), font=("Segoe UI", 16, "bold")).pack(anchor="w")
        descriptions = {
            "split": "Fits one patch per segment and joins them directly.",
            "evolving": "Fits overlapping segment patches and crossfades their renders for smoother transitions.",
            "hybrid": "The PyTorch CNN initializes each segment; evolutionary search refines each patch against spectral loss.",
        }
        ttk.Label(body, text=descriptions.get(mode, "") + " Output duration is kept equal to the input.", wraplength=670).pack(anchor="w", pady=(6, 12))
        row = ttk.Frame(body)
        row.pack(fill="x")
        self.file_label = ttk.Label(row, text="No WAV selected", anchor="w")
        self.file_label.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Choose WAV…", command=self.choose).pack(side="right")
        controls = ttk.Frame(body)
        controls.pack(anchor="w", pady=10)
        ttk.Label(controls, text="Segment length (seconds):").pack(side="left")
        self.segment_var = tk.StringVar(value=str(DEFAULT_SEGMENT_SECONDS))
        ttk.Entry(controls, textvariable=self.segment_var, width=8).pack(side="left", padx=8)
        self.run_button = ttk.Button(body, text="Generate recreation", command=self.start)
        self.run_button.pack(anchor="w", pady=(0, 8))
        self.status = tk.StringVar(value="Choose a WAV file up to 120 seconds.")
        ttk.Label(body, textvariable=self.status).pack(anchor="w", pady=(0, 6))
        self.log_box = tk.Text(body, height=15, wrap="word", state="disabled")
        self.log_box.pack(fill="both", expand=True)
        self.root.after(100, self.poll)

    def choose(self):
        chosen = filedialog.askopenfilename(title="Choose input WAV", filetypes=[("WAV audio", "*.wav")])
        if chosen:
            self.source = Path(chosen)
            self.file_label.configure(text=str(self.source))

    def log(self, text: str):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def start(self):
        if self.source is None:
            messagebox.showinfo("Choose audio", "Choose a WAV file first.")
            return
        try:
            segment_seconds = float(self.segment_var.get())
            if not 1.0 <= segment_seconds <= 30.0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid segment length", "Enter a segment length from 1 to 30 seconds.")
            return
        destination = filedialog.askdirectory(title="Choose where to save the generated recreation", initialdir=str(APP_DIR / "out"))
        if not destination:
            return
        self.run_button.configure(state="disabled")
        self.status.set("Generating; hybrid mode may take a while, especially on CPU.")
        threading.Thread(target=self.worker, args=(self.source, Path(destination), segment_seconds), daemon=True).start()

    def worker(self, source: Path, destination: Path, segment_seconds: float):
        try:
            path = generate(source, self.mode, destination, segment_seconds, lambda text: self.events.put(("log", text)))
            self.events.put(("done", str(path)))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def poll(self):
        try:
            while True:
                kind, text = self.events.get_nowait()
                if kind == "log":
                    self.log(text)
                else:
                    self.run_button.configure(state="normal")
                    if kind == "done":
                        self.status.set("Finished.")
                        self.log("Done: " + text)
                        messagebox.showinfo("Generation complete", "Saved match:\n" + text)
                    else:
                        self.status.set("Generation failed.")
                        self.log("ERROR: " + text)
                        messagebox.showerror("Generation failed", text)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)


def launch_temporal_gui(mode: str):
    root = tk.Tk()
    TemporalWindow(root, mode)
    root.mainloop()
    return 0


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else "split"
    launch_temporal_gui(selected)
