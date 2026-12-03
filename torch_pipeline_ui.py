"""Small desktop front end for the standalone PyTorch and hybrid pipelines."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

APP_DIR = Path(__file__).resolve().parent
PIPELINE = APP_DIR / "torch_audio_pipeline.py"
HYBRID_UI = APP_DIR / "temporal_genopatch.py"
MODEL = APP_DIR / "out" / "patchnet_torch.pt"


class PipelineWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Genopatch — PyTorch")
        self.root.geometry("720x500")
        self.root.minsize(600, 400)
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.input_path: Path | None = None
        self.process: subprocess.Popen | None = None

        body = ttk.Frame(root, padding=16)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="PyTorch audio pipeline", font=("Segoe UI", 17, "bold")).pack(anchor="w")
        ttk.Label(body, text="Train the CNN, match a WAV, or open the full long-form hybrid interface.", wraplength=670).pack(anchor="w", pady=(4, 12))

        file_row = ttk.Frame(body)
        file_row.pack(fill="x", pady=(0, 8))
        self.file_label = ttk.Label(file_row, text="No WAV selected", anchor="w")
        self.file_label.pack(side="left", fill="x", expand=True)
        ttk.Button(file_row, text="Choose WAV…", command=self.choose_audio).pack(side="right")

        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=(0, 10))
        self.train_button = ttk.Button(actions, text="Train / refresh model", command=self.train)
        self.train_button.pack(side="left", padx=(0, 8))
        self.match_button = ttk.Button(actions, text="Match selected WAV", command=self.match)
        self.match_button.pack(side="left", padx=(0, 8))
        self.hybrid_button = ttk.Button(actions, text="Open PyTorch + Genetic Hybrid UI", command=self.open_hybrid)
        self.hybrid_button.pack(side="left")

        self.status = tk.StringVar(value="Ready. Select a WAV to match, or open the hybrid UI.")
        ttk.Label(body, textvariable=self.status).pack(anchor="w", pady=(0, 6))
        self.log_box = tk.Text(body, height=16, wrap="word", state="disabled")
        self.log_box.pack(fill="both", expand=True)
        self.root.after(100, self.poll)

    def choose_audio(self):
        chosen = filedialog.askopenfilename(
            title="Choose reference audio",
            filetypes=[("Audio", "*.wav *.aif *.aiff"), ("All files", "*.*")],
        )
        if chosen:
            self.input_path = Path(chosen)
            self.file_label.configure(text=str(self.input_path))

    def append_log(self, text: str):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def run_command(self, command: list[str], description: str):
        if self.process is not None:
            return
        self.process = subprocess.Popen(
            command, cwd=APP_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", bufsize=1,
        )
        self.status.set(description)
        for button in (self.train_button, self.match_button, self.hybrid_button):
            button.configure(state="disabled")

        def worker():
            assert self.process is not None and self.process.stdout is not None
            for line in self.process.stdout:
                if line.strip():
                    self.events.put(("log", line.rstrip()))
            code = self.process.wait()
            self.events.put(("exit", str(code)))

        threading.Thread(target=worker, daemon=True).start()

    def train(self):
        self.run_command(
            [sys.executable, str(PIPELINE), "train", "--model", str(MODEL),
             "--synthetic-examples", "64", "--epochs", "10", "--device", "auto"],
            "Training PyTorch model…",
        )

    def match(self):
        if self.input_path is None:
            messagebox.showinfo("Choose audio", "Choose a WAV or AIFF file first.")
            return
        if not MODEL.is_file():
            if messagebox.askyesno("Model not found", "Train the starter model before matching?"):
                self.train()
            return
        self.run_command(
            [sys.executable, str(PIPELINE), "match", str(self.input_path), "--model", str(MODEL),
             "--out-dir", str(APP_DIR / "out"), "--device", "auto"],
            "Matching audio…",
        )

    def open_hybrid(self):
        if not HYBRID_UI.is_file():
            messagebox.showerror("Missing hybrid UI", f"Could not find {HYBRID_UI.name}.")
            return
        try:
            subprocess.Popen([sys.executable, str(HYBRID_UI), "hybrid"], cwd=APP_DIR)
            self.status.set("Opened the PyTorch + Genetic Hybrid interface.")
        except OSError as exc:
            messagebox.showerror("Could not open hybrid UI", str(exc))

    def poll(self):
        try:
            while True:
                kind, text = self.events.get_nowait()
                if kind == "log":
                    self.append_log(text)
                else:
                    code = int(text)
                    self.process = None
                    for button in (self.train_button, self.match_button, self.hybrid_button):
                        button.configure(state="normal")
                    self.status.set("Finished successfully." if code == 0 else f"Command failed (exit code {code}).")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)


def main() -> int:
    root = tk.Tk()
    PipelineWindow(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
