"""GUI for creating pseudo-labeled audio examples for Genopatch training.

An audio file by itself does not contain the synthesizer's 240 gene values.
This tool runs Genopatch's audio-to-patch search, then saves the source audio
beside the estimated gene vector so the pair can be used as a training example.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_DIR = Path(__file__).resolve().parent
RUNNER = APP_DIR / "longform_genopatch.py"
TRAINING_DIR = APP_DIR / "training_audio"
AUDIO_TYPES = (".wav", ".aif", ".aiff")
EXPECTED_GENES = 240


class TrainingAudioImporter:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Genopatch Training Audio Importer")
        root.geometry("700x480")
        root.minsize(580, 400)

        self.selected_path: Path | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.busy = False

        outer = ttk.Frame(root, padding=16)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Add audio to training_audio", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text=(
                "Choose WAV or AIFF audio. Genopatch will search for a matching synth patch, "
                "then copy the audio and estimated 240-gene labels into training_audio/. "
                "Audio alone cannot reveal exact synth settings, so these labels are estimates."
            ),
            wraplength=650,
            justify="left",
        ).pack(anchor="w", pady=(8, 12))

        file_row = ttk.Frame(outer)
        file_row.pack(fill="x")
        self.file_label = ttk.Label(file_row, text="No audio selected", anchor="w")
        self.file_label.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.choose_button = ttk.Button(file_row, text="Choose audio…", command=self.choose_audio)
        self.choose_button.pack(side="right")

        self.run_button = ttk.Button(outer, text="Analyze and add to training folder", command=self.start_import)
        self.run_button.pack(anchor="w", pady=(12, 8))
        self.status = tk.StringVar(value="Select an audio file to begin.")
        ttk.Label(outer, textvariable=self.status).pack(anchor="w", pady=(0, 6))

        self.log = tk.Text(outer, height=14, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(self.log, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

        self.root.after(100, self.poll_events)

    def choose_audio(self):
        chosen = filedialog.askopenfilename(
            title="Choose audio to add",
            filetypes=[("WAV / AIFF audio", "*.wav *.aif *.aiff"), ("All files", "*.*")],
        )
        if chosen:
            self.selected_path = Path(chosen)
            self.file_label.configure(text=str(self.selected_path))
            self.status.set("Ready to search for a matching patch.")

    def append_log(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start_import(self):
        if self.busy:
            return
        if self.selected_path is None:
            messagebox.showinfo("Choose audio", "Choose a WAV or AIFF file first.")
            return
        if self.selected_path.suffix.lower() not in AUDIO_TYPES:
            messagebox.showerror("Unsupported format", "Choose a WAV or AIFF file.")
            return
        if not self.selected_path.is_file():
            messagebox.showerror("File not found", "The selected audio file no longer exists.")
            return
        if not RUNNER.is_file():
            messagebox.showerror("Missing Genopatch runner", f"Could not find {RUNNER.name} in the project folder.")
            return

        self.busy = True
        self.choose_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.status.set("Analyzing audio and searching for a patch… this may take a while.")
        self.append_log(f"Input: {self.selected_path}")
        threading.Thread(target=self.import_worker, args=(self.selected_path,), daemon=True).start()

    def import_worker(self, source: Path):
        try:
            TRAINING_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="genopatch-import-") as temp_name:
                output_dir = Path(temp_name)
                command = [
                    sys.executable,
                    str(RUNNER),
                    "--cli",
                    str(source),
                    "--out-dir",
                    str(output_dir),
                ]
                self.events.put(("log", "Running patch search; output will appear here."))
                process = subprocess.Popen(
                    command,
                    cwd=APP_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    bufsize=1,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    if line.strip():
                        self.events.put(("log", line.rstrip()))
                return_code = process.wait()
                if return_code != 0:
                    raise RuntimeError(f"Genopatch exited with status {return_code}. Check the log above.")

                patch_path = output_dir / "best_patch.json"
                if not patch_path.is_file():
                    raise RuntimeError("The run completed but did not create best_patch.json in its output folder.")
                patch = json.loads(patch_path.read_text(encoding="utf-8"))
                genes = patch.get("genes") if isinstance(patch, dict) else None
                if not isinstance(genes, list) or len(genes) != EXPECTED_GENES:
                    actual = len(genes) if isinstance(genes, list) else "missing"
                    raise RuntimeError(f"Expected {EXPECTED_GENES} gene values in the patch; found {actual}.")
                values = [float(value) for value in genes]
                if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
                    raise RuntimeError("The patch contains gene values outside the valid [0, 1] range.")

                audio_dest, json_dest = self.unique_destinations(source)
                # Stage both outputs before moving them into the training folder.
                staged_audio = TRAINING_DIR / (audio_dest.name + ".importing")
                staged_json = TRAINING_DIR / (json_dest.name + ".importing")
                try:
                    shutil.copy2(source, staged_audio)
                    sidecar = {
                        "genes": values,
                        "source_audio": source.name,
                        "label_type": "estimated_genopatch_fit",
                        "note": "Estimated by fitting the Genopatch synthesizer to this audio; not ground-truth synth settings.",
                    }
                    staged_json.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
                    os.replace(staged_audio, audio_dest)
                    os.replace(staged_json, json_dest)
                finally:
                    staged_audio.unlink(missing_ok=True)
                    staged_json.unlink(missing_ok=True)

            self.events.put(("done", f"Added training pair:\n{audio_dest}\n{json_dest}"))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    @staticmethod
    def unique_destinations(source: Path) -> tuple[Path, Path]:
        stem = source.stem.strip() or "training_audio"
        candidate = stem
        index = 2
        while any((TRAINING_DIR / f"{candidate}{suffix}").exists() for suffix in (*AUDIO_TYPES, ".json")):
            candidate = f"{stem} ({index})"
            index += 1
        return TRAINING_DIR / f"{candidate}{source.suffix.lower()}", TRAINING_DIR / f"{candidate}.json"

    def poll_events(self):
        try:
            while True:
                kind, text = self.events.get_nowait()
                if kind == "log":
                    self.append_log(text)
                else:
                    self.busy = False
                    self.choose_button.configure(state="normal")
                    self.run_button.configure(state="normal")
                    if kind == "done":
                        self.status.set("Training example created.")
                        self.append_log(text)
                        messagebox.showinfo("Import complete", text)
                    else:
                        self.status.set("Import failed.")
                        self.append_log("ERROR: " + text)
                        messagebox.showerror("Import failed", text)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_events)


def main() -> None:
    root = tk.Tk()
    TrainingAudioImporter(root)
    root.mainloop()


if __name__ == "__main__":
    main()
