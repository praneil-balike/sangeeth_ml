from __future__ import annotations

import csv
from pathlib import Path
from typing import Protocol
import numpy as np

from .types import PitchTrack


class PitchExtractor(Protocol):
    name: str
    def extract(self, path: str | Path) -> PitchTrack: ...


def read_contour(path: str | Path) -> PitchTrack:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"time_s", "f0_hz"}.issubset(rows[0]):
        raise ValueError("Contour CSV needs time_s and f0_hz columns and at least one row")
    try:
        time = np.array([float(r["time_s"]) for r in rows])
        f0 = np.array([float(r["f0_hz"]) if r["f0_hz"].strip() else np.nan for r in rows])
        voiced = np.array([r.get("voiced", "").strip().lower() not in ("0", "false", "no") if r.get("voiced", "").strip() else True for r in rows])
        confidence = np.array([float(r["confidence"]) if r.get("confidence", "").strip() else np.nan for r in rows]) if "confidence" in rows[0] else None
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Invalid contour CSV: {exc}") from exc
    return PitchTrack(time, f0, voiced, confidence)


def compiam_array_to_track(result) -> PitchTrack:
    arr = np.asarray(result, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("compIAM predict() must return an N×2 [time_s, f0_hz] array")
    return PitchTrack(arr[:, 0], arr[:, 1], np.ones(len(arr), dtype=bool))


class CompiamExtractor:
    name = "compiam:melody:ftanet-carnatic"

    def extract(self, path: str | Path) -> PitchTrack:
        try:
            import compiam
        except ImportError as exc:
            raise RuntimeError("compIAM is unavailable. Use Python 3.9–3.11 and install compiam plus TensorFlow; see README.") from exc
        try:
            model = compiam.load_model("melody:ftanet-carnatic")
            result = model.predict(str(path))
        except Exception as exc:
            raise RuntimeError(f"compIAM FTANet loading/inference failed: {exc}. Check model weights and TensorFlow setup in README.") from exc
        return compiam_array_to_track(result)


class PyinExtractor:
    name = "pyin"

    def extract(self, path: str | Path) -> PitchTrack:
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError("pYIN needs the audio extra: pip install -e '.[audio]'") from exc
        try:
            y, sr = librosa.load(str(path), sr=None, mono=True)
            f0, voiced, prob = librosa.pyin(y, sr=sr, fmin=65, fmax=1100, frame_length=2048, hop_length=256)
        except Exception as exc:
            raise RuntimeError(f"pYIN audio decoding or extraction failed: {exc}") from exc
        time = librosa.times_like(f0, sr=sr, hop_length=256)
        return PitchTrack(time, f0, voiced, prob)


def extractor(name: str) -> PitchExtractor:
    return {"compiam": CompiamExtractor, "pyin": PyinExtractor}[name]()
