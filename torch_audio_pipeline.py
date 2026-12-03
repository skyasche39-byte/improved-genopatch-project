"""PyTorch audio-to-patch model and (1 + lambda) evolutionary tuner.

This is an opt-in pipeline alongside the existing Genopatch engine. It keeps
its 240 normalized gene outputs and delegates synthesis to the existing
long-form SynthEngine. Log-mel features are computed with torch (no torchaudio).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Iterable

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.signal import resample_poly
from scipy.io import wavfile

import longform_genopatch as longform

engine = longform.engine
N_GENES = int(engine.N_GENES)
MAX_SECONDS = 120.0
FEATURE_SR = 22050
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80
FEATURE_FRAMES = 384


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this PyTorch installation.")
        if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested but is not available on this device.")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_filterbank(device: torch.device) -> torch.Tensor:
    frequencies = torch.linspace(0, FEATURE_SR / 2, N_FFT // 2 + 1, device=device)
    mel_points = torch.linspace(_hz_to_mel(torch.tensor(0.0, device=device)),
                                _hz_to_mel(torch.tensor(FEATURE_SR / 2, device=device)),
                                N_MELS + 2, device=device)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    left, center, right = hz_points[:-2, None], hz_points[1:-1, None], hz_points[2:, None]
    rising = (frequencies[None, :] - left) / (center - left).clamp_min(1e-8)
    falling = (right - frequencies[None, :]) / (right - center).clamp_min(1e-8)
    return torch.minimum(rising, falling).clamp(0.0, 1.0)


def _to_mono_float(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio)
    if x.ndim > 1:
        x = x.astype(np.float32).mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        limits = np.iinfo(x.dtype)
        x = x.astype(np.float32) / max(abs(limits.min), limits.max)
    else:
        x = x.astype(np.float32)
    if not len(x):
        raise ValueError("Audio is empty.")
    return x


def log_mel_features(audio: np.ndarray, sample_rate: int, device: torch.device | str = "cpu", use_rms: bool = True) -> torch.Tensor:
    """Return [2, n_mels, feature_frames] (mel + optional repeated RMS channel)."""
    device = torch.device(device)
    x = _to_mono_float(audio)
    if len(x) / int(sample_rate) > MAX_SECONDS + 1e-6:
        raise ValueError("Audio exceeds the 120 second maximum.")
    if int(sample_rate) != FEATURE_SR:
        from math import gcd
        divisor = gcd(int(sample_rate), FEATURE_SR)
        x = resample_poly(x, FEATURE_SR // divisor, int(sample_rate) // divisor).astype(np.float32)
    wave = torch.from_numpy(np.ascontiguousarray(x)).to(device)
    window = torch.hann_window(N_FFT, device=device)
    spectrum = torch.stft(wave, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT,
                          window=window, center=True, return_complex=True).abs()
    mel = (_mel_filterbank(device) @ spectrum).clamp_min(1e-6).log10()
    mel = (mel - mel.mean()) / mel.std(unbiased=False).clamp_min(1e-4)
    mel = F.interpolate(mel[None, None], size=(N_MELS, FEATURE_FRAMES), mode="bilinear", align_corners=False)[0, 0]
    if use_rms:
        frames = wave.unfold(0, N_FFT, HOP_LENGTH)
        rms = frames.square().mean(dim=-1).clamp_min(1e-10).sqrt().log()
        rms = (rms - rms.mean()) / rms.std(unbiased=False).clamp_min(1e-4)
        rms = F.interpolate(rms[None, None, None, :], size=(N_MELS, FEATURE_FRAMES), mode="bilinear", align_corners=False)[0, 0]
    else:
        rms = torch.zeros_like(mel)
    return torch.stack((mel, rms), dim=0).detach().cpu().float()


class LogMelPatchCNN(nn.Module):
    """Compact CNN mapping log-mel/RMS maps to the existing normalized genes."""
    def __init__(self, n_genes: int = N_GENES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 24, 5, stride=2, padding=2), nn.BatchNorm2d(24), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 12)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 12, 512), nn.GELU(),
                                  nn.Dropout(0.15), nn.Linear(512, n_genes), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def _load_audio(path: Path) -> tuple[int, np.ndarray]:
    sr, audio = wavfile.read(str(path))
    audio = _to_mono_float(audio)
    if len(audio) / int(sr) > MAX_SECONDS + 1e-6:
        raise ValueError(f"{path.name} exceeds {MAX_SECONDS:.0f} seconds.")
    return int(sr), audio


def _sidecar_genes(path: Path) -> np.ndarray | None:
    for sidecar in (path.with_suffix(".json"), path.with_name(path.stem + ".genes.json")):
        if not sidecar.is_file():
            continue
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        genes = payload.get("genes") if isinstance(payload, dict) else payload
        arr = np.asarray(genes, dtype=np.float32).reshape(-1)
        if arr.size != N_GENES or not np.isfinite(arr).all() or np.any((arr < 0) | (arr > 1)):
            raise ValueError(f"{sidecar.name} must contain {N_GENES} finite gene values in [0, 1].")
        return arr
    return None


def _make_synth():
    cls = engine.SynthEngine
    try:
        return cls(sr=engine.SR_RENDER)
    except TypeError:
        return cls()


def _render(synth, genes: np.ndarray, duration: float, sr: int) -> np.ndarray:
    audio = synth.render(genes, sr=sr, duration=duration, stereo=False, quality="full")
    return _to_mono_float(np.asarray(audio))


def train_model(training_dir: Path, model_path: Path, synthetic_examples: int = 128,
                epochs: int = 30, batch_size: int = 16, learning_rate: float = 1e-3,
                device_name: str = "auto", log=print) -> Path:
    device = choose_device(device_name)
    records: list[tuple[torch.Tensor, np.ndarray]] = []
    training_dir.mkdir(parents=True, exist_ok=True)
    for audio_path in sorted(p for p in training_dir.iterdir() if p.suffix.lower() in {".wav", ".aif", ".aiff"}):
        genes = _sidecar_genes(audio_path)
        if genes is None:
            log(f"Skipping {audio_path.name}: no matching 240-gene sidecar.")
            continue
        sr, audio = _load_audio(audio_path)
        records.append((log_mel_features(audio, sr), genes))
    if synthetic_examples > 0:
        synth = _make_synth()
        rng = np.random.default_rng(42)
        duration = min(float(engine.DURATION_S), 2.0)
        sr = int(engine.SR_RENDER)
        for idx in range(synthetic_examples):
            genes = rng.random(N_GENES, dtype=np.float32)
            rendered = _render(synth, genes, duration, sr)
            records.append((log_mel_features(rendered, sr), genes))
            if (idx + 1) % 16 == 0 or idx + 1 == synthetic_examples:
                log(f"Generated synthetic training pair {idx + 1}/{synthetic_examples}")
    if len(records) < 2:
        raise RuntimeError("Need at least two labeled or synthetic examples to train the CNN.")

    x = torch.stack([row[0] for row in records])
    y = torch.from_numpy(np.stack([row[1] for row in records])).float()
    dataset = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=max(1, batch_size), shuffle=True,
                                         pin_memory=device.type == "cuda")
    model = LogMelPatchCNN(N_GENES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.SmoothL1Loss()
    model.train()
    for epoch in range(max(1, epochs)):
        losses = []
        for features, genes in loader:
            features = features.to(device, non_blocking=device.type == "cuda")
            genes = genes.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), genes)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            log(f"CNN epoch {epoch + 1}/{epochs} | smooth-L1={np.mean(losses):.6f} | {device}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "n_genes": N_GENES,
                "feature_config": {"sample_rate": FEATURE_SR, "n_fft": N_FFT, "hop": HOP_LENGTH,
                                   "n_mels": N_MELS, "frames": FEATURE_FRAMES, "use_rms": True}}, model_path)
    log(f"Saved PyTorch checkpoint: {model_path}")
    return model_path


def predict_genes(audio: np.ndarray, sr: int, model_path: Path, device_name: str = "auto") -> np.ndarray:
    device = choose_device(device_name)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if int(checkpoint.get("n_genes", -1)) != N_GENES:
        raise ValueError(f"Checkpoint expects a different output size; this synth has {N_GENES} genes.")
    model = LogMelPatchCNN(N_GENES)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    features = log_mel_features(audio, sr).unsqueeze(0).to(device)
    with torch.inference_mode():
        genes = model(features)[0].cpu().numpy()
    return np.clip(genes, 0.0, 1.0).astype(np.float64)


def _stft_magnitude(audio: np.ndarray, fft_size: int) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if len(x) < fft_size:
        x = np.pad(x, (0, fft_size - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, fft_size)[::max(fft_size // 4, 1)]
    window = np.hanning(fft_size).astype(np.float32)
    return np.abs(np.fft.rfft(frames * window, axis=1)).astype(np.float32).T


def multi_scale_spectral_loss(target: np.ndarray, candidate: np.ndarray) -> float:
    """Multi-resolution log-magnitude plus spectral-convergence score; lower is better."""
    a, b = _to_mono_float(target), _to_mono_float(candidate)
    n = min(len(a), len(b))
    if n == 0:
        return float("inf")
    a, b = a[:n], b[:n]
    losses = []
    for fft_size in (256, 512, 1024, 2048):
        ref = _stft_magnitude(a, fft_size)
        pred = _stft_magnitude(b, fft_size)
        log_error = np.mean(np.abs(np.log1p(ref * 10.0) - np.log1p(pred * 10.0)))
        convergence = np.linalg.norm(ref - pred) / max(np.linalg.norm(ref), 1e-8)
        losses.append(float(log_error + 0.5 * convergence))
    return float(np.mean(losses))


def tune_genes(target: np.ndarray, target_sr: int, initial_genes: np.ndarray, synth,
               generations: int = 40, population: int = 8, sigma: float = 0.08,
               device_name: str = "auto", log=print) -> tuple[np.ndarray, np.ndarray, float]:
    """(1 + lambda) ES around the CNN parent with exponentially decaying noise."""
    sr = int(engine.SR_RENDER)
    duration = len(target) / int(target_sr)
    if duration > MAX_SECONDS:
        raise ValueError("Target exceeds 120 seconds.")
    target_at_sr = resample_poly(_to_mono_float(target), sr // math.gcd(sr, int(target_sr)),
                                 int(target_sr) // math.gcd(sr, int(target_sr))).astype(np.float32)
    parent = np.clip(np.asarray(initial_genes, dtype=np.float64).reshape(N_GENES), 0.0, 1.0)
    parent_audio = _render(synth, parent, duration, sr)
    best_loss = multi_scale_spectral_loss(target_at_sr, parent_audio)
    best_audio = parent_audio
    log(f"CNN initial spectral loss={best_loss:.5f}")
    rng = np.random.default_rng()
    for generation in range(max(0, generations)):
        decay = (0.12 ** (generation / max(generations - 1, 1))) if generations > 1 else 1.0
        generation_sigma = max(0.003, sigma * decay)
        winner, winner_audio, winner_loss = parent, parent_audio, best_loss
        for _ in range(max(1, population)):
            child = np.clip(parent + rng.normal(0.0, generation_sigma, size=N_GENES), 0.0, 1.0)
            child_audio = _render(synth, child, duration, sr)
            score = multi_scale_spectral_loss(target_at_sr, child_audio)
            if score < winner_loss:
                winner, winner_audio, winner_loss = child, child_audio, score
        if winner_loss < best_loss:
            parent, parent_audio, best_loss = winner.copy(), winner_audio, winner_loss
        if generation == 0 or (generation + 1) % 5 == 0 or generation + 1 == generations:
            log(f"ES generation {generation + 1}/{generations} | loss={best_loss:.5f} | sigma={generation_sigma:.4f}")
    return parent, parent_audio, best_loss


def match_file(input_path: Path, model_path: Path, output_dir: Path, generations: int = 40,
               population: int = 8, device_name: str = "auto", log=print) -> Path:
    sr, target = _load_audio(input_path)
    initial = predict_genes(target, sr, model_path, device_name)
    synth = _make_synth()
    genes, audio, loss = tune_genes(target, sr, initial, synth, generations, population, device_name=device_name, log=log)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_sr = int(engine.SR_RENDER)
    expected = round(len(target) / sr * output_sr)
    audio = audio[:expected] if len(audio) >= expected else np.pad(audio, (0, expected - len(audio)))
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 1.0:
        audio = audio / peak
    wav_path = output_dir / "torch_match.wav"
    wavfile.write(str(wav_path), output_sr, np.clip(audio, -1.0, 1.0).astype(np.float32))
    (output_dir / "torch_match_patch.json").write_text(json.dumps({
        "n_genes": N_GENES, "genes": genes.tolist(), "spectral_loss": loss,
        "input_duration_seconds": len(target) / sr, "render_sample_rate": output_sr,
        "model": str(model_path), "tuner": "(1+lambda) evolution strategy",
    }, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {wav_path} ({len(audio) / output_sr:.3f}s), spectral loss={loss:.5f}")
    return wav_path


def main() -> int:
    parser = argparse.ArgumentParser(description="PyTorch log-mel Genopatch pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train CNN from labeled training_audio pairs and synthetic patches")
    train.add_argument("--training-dir", type=Path, default=Path(__file__).resolve().parent / "training_audio")
    train.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "out" / "patchnet_torch.pt")
    train.add_argument("--synthetic-examples", type=int, default=128)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    match = sub.add_parser("match", help="Predict genes then refine them against a target WAV")
    match.add_argument("input", type=Path)
    match.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "out" / "patchnet_torch.pt")
    match.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "out")
    match.add_argument("--generations", type=int, default=40)
    match.add_argument("--population", type=int, default=8)
    match.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "train":
        train_model(args.training_dir, args.model, args.synthetic_examples, args.epochs, args.batch_size, device_name=args.device)
    else:
        match_file(args.input, args.model, args.out_dir, args.generations, args.population, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
