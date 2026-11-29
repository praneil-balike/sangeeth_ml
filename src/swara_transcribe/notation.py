from __future__ import annotations

import numpy as np
from .types import NoteEvent, PitchTrack

SWARAS = ("S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3")
ALIASES = {2: ["G1"], 3: ["R3"], 9: ["N1"], 10: ["D3"]}


def normalize(track: PitchTrack, sa_hz: float) -> np.ndarray:
    if not np.isfinite(sa_hz) or sa_hz <= 0:
        raise ValueError("Sa must be a finite positive frequency in Hz")
    cents = np.full(len(track.time_s), np.nan)
    cents[track.voiced] = 1200 * np.log2(track.f0_hz[track.voiced] / sa_hz)
    return cents


def pitch_identity(cents: float) -> tuple[int, int, str, list[str], float]:
    # Half-up is deterministic, including negative half-semitone values.
    k = int(np.floor(cents / 100 + 0.5))
    octave, pc = divmod(k, 12)
    return pc, octave, SWARAS[pc], ALIASES.get(pc, []).copy(), float(cents - 100 * k)


def display(event: NoteEvent) -> str:
    if event.pitch_class is None:
        return event.swara
    suffix = "'" * max(event.octave or 0, 0) + "," * max(-(event.octave or 0), 0)
    return event.swara + suffix


def notation(events: list[NoteEvent]) -> str:
    return " ".join(f"{display(e)}({e.end_s-e.start_s:.2f}s)" for e in events) + "\n"
