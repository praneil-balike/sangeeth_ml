from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class PitchTrack:
    time_s: np.ndarray
    f0_hz: np.ndarray
    voiced: np.ndarray
    confidence: np.ndarray | None = None

    def __post_init__(self):
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.f0_hz = np.asarray(self.f0_hz, dtype=float)
        self.voiced = np.asarray(self.voiced, dtype=bool)
        if self.time_s.ndim != 1 or len(self.time_s) != len(self.f0_hz) or len(self.time_s) != len(self.voiced):
            raise ValueError("Pitch arrays must be aligned one-dimensional arrays")
        if not np.all(np.isfinite(self.time_s)) or np.any(np.diff(self.time_s) <= 0) or np.any(self.time_s < 0):
            raise ValueError("Timestamps must be finite, nonnegative, and strictly increasing")
        valid = self.voiced & np.isfinite(self.f0_hz) & (self.f0_hz > 0)
        self.voiced = valid
        self.f0_hz = np.where(valid, self.f0_hz, np.nan)
        if self.confidence is not None:
            self.confidence = np.asarray(self.confidence, dtype=float)
            if self.confidence.shape != self.f0_hz.shape:
                raise ValueError("Confidence must align with pitch")
            self.confidence = np.where(np.isfinite(self.confidence), self.confidence, np.nan)

    def end_s(self, audio_duration: float | None = None) -> float:
        if len(self.time_s) == 0:
            return float(audio_duration or 0)
        hop = float(np.median(np.diff(self.time_s))) if len(self.time_s) > 1 else 0.01
        return max(float(self.time_s[-1] + hop), float(audio_duration or 0))


@dataclass
class NoteEvent:
    start_s: float
    end_s: float
    pitch_class: int | None
    octave: int | None
    swara: str
    alternatives: list[str] = field(default_factory=list)
    median_cents: float | None = None
    tuning_error_cents: float | None = None
    quality_score: float | None = None
    ornament: str = "uncertain"

    def __post_init__(self):
        if not (math.isfinite(self.start_s) and math.isfinite(self.end_s) and self.end_s > self.start_s):
            raise ValueError("Event must have finite increasing bounds")
        if self.pitch_class is not None and (not isinstance(self.pitch_class, int) or not 0 <= self.pitch_class <= 11):
            raise ValueError("Pitch class must be 0–11 or None")
        if self.pitch_class is not None and self.octave is None:
            raise ValueError("Pitched event needs an octave")
