from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .notation import normalize, pitch_identity
from .types import NoteEvent, PitchTrack


@dataclass
class DecoderConfig:
    bridge_gap_ms: float = 30
    median_ms: float = 30
    anchor_ms: float = 60
    anchor_tolerance_cents: float = 35
    max_anchor_slope_cents_s: float = 450

    def __post_init__(self):
        values = (self.bridge_gap_ms, self.median_ms, self.anchor_ms,
                  self.anchor_tolerance_cents, self.max_anchor_slope_cents_s)
        if not np.all(np.isfinite(values)) or self.bridge_gap_ms < 0 or self.median_ms < 0 or self.anchor_ms <= 0 or self.anchor_tolerance_cents <= 0 or self.max_anchor_slope_cents_s <= 0:
            raise ValueError("Decoder thresholds must be positive (bridge and median may be zero)")


def _boundaries(t: np.ndarray, end: float) -> np.ndarray:
    if not len(t):
        return np.array([0.0])
    return np.r_[t, end]


def _runs(values: np.ndarray):
    if not len(values):
        return
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            yield start, i
            start = i


def _make_event(start: float, end: float, values: np.ndarray, ornament="stable", forced=None) -> NoteEvent:
    if forced == "REST" or len(values) == 0 or not np.any(np.isfinite(values)):
        return NoteEvent(start, end, None, None, "REST", ornament="rest")
    finite = values[np.isfinite(values)]
    med = float(np.median(finite))
    pc, octv, label, aliases, error = pitch_identity(med)
    dispersion = float(np.median(np.abs(finite - med)))
    quality = max(0.0, min(1.0, 1 - abs(error) / 100 - dispersion / 180))
    if forced == "UNKNOWN" or (abs(error) > 70 and dispersion > 60):
        return NoteEvent(start, end, None, None, "UNKNOWN", [label] + aliases, med, error, min(quality, 0.3), "uncertain")
    return NoteEvent(start, end, pc, octv, label, aliases, med, error, quality, ornament)


def _bridge(cents: np.ndarray, voiced: np.ndarray, t: np.ndarray, cfg: DecoderConfig):
    v = voiced.copy()
    c = cents.copy()
    for a, b in _runs(v):
        if v[a] or a == 0 or b == len(v):
            continue
        if t[b] - t[a-1] <= cfg.bridge_gap_ms / 1000 + np.median(np.diff(t)):
            c[a:b] = np.interp(t[a:b], [t[a-1], t[b]], [c[a-1], c[b]])
            v[a:b] = True
    return c, v


def _smooth(c: np.ndarray, v: np.ndarray, t: np.ndarray, cfg: DecoderConfig) -> np.ndarray:
    out = c.copy()
    radius = cfg.median_ms / 2000
    for a, b in _runs(v):
        if not v[a]:
            continue
        for i in range(a, b):
            values = c[a:b][np.abs(t[a:b] - t[i]) <= radius]
            out[i] = np.median(values)
    return out


def decode(track: PitchTrack, sa_hz: float, mode: str = "contour", config: DecoderConfig | None = None,
           audio_duration: float | None = None) -> tuple[list[NoteEvent], np.ndarray, dict]:
    cfg = config or DecoderConfig()
    if mode not in ("contour", "quantize"):
        raise ValueError("Decoder must be contour or quantize")
    raw = normalize(track, sa_hz)
    t = track.time_s
    if not len(t):
        return [], raw, {"anchors": [], "boundaries": []}
    # Recurse on contiguous timestamp blocks so an absent span becomes a rest
    # without sacrificing the first voiced sample after it.
    hop = float(np.median(np.diff(t))) if len(t) > 1 else .01
    splits = np.flatnonzero(np.diff(t) > max(3 * hop, .06)) + 1
    if len(splits):
        all_events = []
        smooth_parts = []
        all_anchors = []
        bounds = np.r_[0, splits, len(t)]
        for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            sub = PitchTrack(t[a:b], track.f0_hz[a:b], track.voiced[a:b],
                             track.confidence[a:b] if track.confidence is not None else None)
            block_end = min(float(t[b-1] + hop), float(t[b])) if b < len(t) else audio_duration
            ev, sm, dbg = decode(sub, sa_hz, mode, cfg, block_end)
            all_events.extend(ev)
            smooth_parts.append(sm)
            all_anchors.extend(dbg["anchors"])
            if b < len(t) and ev[-1].end_s < t[b]:
                all_events.append(_make_event(ev[-1].end_s, float(t[b]), np.array([]), forced="REST"))
        return all_events, np.concatenate(smooth_parts), {"anchors": all_anchors, "boundaries": [e.start_s for e in all_events[1:]]}
    edge = _boundaries(t, track.end_s(audio_duration))
    voiced = track.voiced.copy()
    work, effective = _bridge(raw, voiced, t, cfg) if mode == "contour" else (raw, voiced)
    smooth = _smooth(work, effective, t, cfg) if mode == "contour" else work
    events: list[NoteEvent] = []
    anchors: list[dict] = []
    for a, b in _runs(effective):
        if not effective[a]:
            events.append(_make_event(edge[a], edge[b], np.array([]), forced="REST"))
            continue
        if mode == "quantize":
            keys = np.floor(smooth[a:b] / 100 + .5).astype(int)
            for x, y in _runs(keys):
                events.append(_make_event(edge[a+x], edge[a+y], raw[a+x:a+y]))
            continue
        vals = smooth[a:b]
        keys = np.floor(vals / 100 + .5).astype(int)
        error = np.abs(vals - keys * 100)
        # Stable plateaus are anchors; short flat notes remain eligible.
        groups = []
        for x, y in _runs(keys):
            length = edge[a+y] - edge[a+x]
            slope = np.abs(np.diff(vals[x:y]) / np.diff(t[a+x:a+y])) if y-x > 1 else np.array([0.])
            if (length >= cfg.anchor_ms / 1000 or (y-x >= 2 and length >= .025)) and np.median(error[x:y]) <= cfg.anchor_tolerance_cents and np.median(slope) <= cfg.max_anchor_slope_cents_s:
                groups.append((a+x, a+y, int(keys[x])))
        reversals = np.count_nonzero(np.diff(np.sign(np.diff(vals))) != 0) if len(vals) > 2 else 0
        if (len(groups) >= 2 and groups[0][0] == a and groups[-1][1] == b
                and groups[0][2] == groups[-1][2] and np.ptp(vals) > 120
                and reversals >= 4
                and all(edge[y] - edge[x] < cfg.anchor_ms / 1000 for x, y, key in groups[1:-1]
                        if key != groups[0][2])):
            anchor_values = np.r_[smooth[groups[0][0]:groups[0][1]], smooth[groups[-1][0]:groups[-1][1]]]
            events.append(_make_event(edge[a], edge[b], anchor_values, "oscillatory"))
            for x, y, key in (groups[0], groups[-1]):
                anchors.append({"start_s": float(edge[x]), "end_s": float(edge[y]), "pitch_class": key % 12, "octave": key // 12})
            continue
        if not groups:
            finite = raw[a:b][np.isfinite(raw[a:b])]
            uncertain = (np.ptp(vals) > 150 and reversals >= 3) or (np.ptp(vals) > 250)
            events.append(_make_event(edge[a], edge[b], finite, "uncertain" if uncertain else "stable", "UNKNOWN" if uncertain else None))
            continue
        # Partition transition regions at their midpoint. They stay in a neighbor's
        # event and are always retained in raw arrays/plot.
        cuts = [a]
        for (_, prev_end, _), (next_start, _, _) in zip(groups, groups[1:]):
            cuts.append((prev_end + next_start) // 2)
        cuts.append(b)
        for j, (x, y, key) in enumerate(groups):
            start, stop = cuts[j], cuts[j+1]
            if stop <= start:
                continue
            segment = raw[start:stop]
            oscillation = np.ptp(smooth[start:stop]) > 120 and np.count_nonzero(np.diff(np.sign(np.diff(smooth[start:stop]))) != 0) >= 2
            label_values = smooth[x:y]
            ev = _make_event(edge[start], edge[stop], label_values, "oscillatory" if oscillation else ("glide" if np.ptp(smooth[start:stop]) > 100 else "stable"))
            events.append(ev)
            anchors.append({"start_s": float(edge[x]), "end_s": float(edge[y]), "pitch_class": key % 12, "octave": key // 12})
    # Fill missing stretches caused by split runs or unusual input; maintain nonoverlap.
    events.sort(key=lambda e: e.start_s)
    filled = []
    cursor = float(edge[0])
    for e in events:
        if e.start_s > cursor + 1e-9:
            filled.append(_make_event(cursor, e.start_s, np.array([]), forced="REST"))
        if e.start_s < cursor - 1e-9:
            e.start_s = cursor
        if e.end_s > e.start_s:
            filled.append(e)
            cursor = e.end_s
    if cursor < edge[-1] - 1e-9:
        filled.append(_make_event(cursor, edge[-1], np.array([]), forced="REST"))
    return filled, smooth, {"anchors": anchors, "boundaries": [e.start_s for e in filled[1:]]}
