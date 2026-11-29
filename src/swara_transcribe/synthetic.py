from __future__ import annotations
import numpy as np
from .types import PitchTrack


def simple_track(sa_hz: float = 220) -> PitchTrack:
    t = np.arange(0, 2.0, .01)
    cents = np.full(len(t), np.nan)
    cents[(t >= .1) & (t < .5)] = 0
    cents[(t >= .55) & (t < .95)] = 200
    cents[(t >= 1.0) & (t < 1.4)] = 300
    cents[(t >= 1.45) & (t < 1.85)] = 0
    # Short glides into and out of the second pitch.
    cents[(t >= .5) & (t < .55)] = np.linspace(0, 200, np.count_nonzero((t >= .5) & (t < .55)))
    voiced = np.isfinite(cents)
    return PitchTrack(t, np.where(voiced, sa_hz * 2 ** (cents / 1200), np.nan), voiced)
