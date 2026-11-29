from __future__ import annotations

from dataclasses import asdict
import csv
import json
from pathlib import Path
import numpy as np

from .notation import notation
from .types import NoteEvent, PitchTrack


def _number(value):
    return None if value is None or not np.isfinite(value) else float(value)


def result_dict(track: PitchTrack, events: list[NoteEvent], raw_cents: np.ndarray, smooth_cents: np.ndarray,
                *, input_name: str, sa_hz: float, tonic_source: str, extractor: str, decoder: str,
                config: dict, warnings: list[str], debug: dict) -> dict:
    return {
        "schema_version": "1.0", "input_filename": input_name, "tonic_hz": sa_hz,
        "tonic_source": tonic_source, "extractor": extractor, "decoder": decoder,
        "config": config, "warnings": warnings, "notes": [asdict(e) for e in events],
        "contour": [{"time_s": float(t), "f0_hz": _number(f), "voiced": bool(v),
                     "confidence": _number(track.confidence[i]) if track.confidence is not None else None,
                     "raw_cents": _number(raw_cents[i]), "smoothed_cents": _number(smooth_cents[i])}
                    for i, (t, f, v) in enumerate(zip(track.time_s, track.f0_hz, track.voiced))],
        "debug": debug,
    }


def plot_png(path: Path, track: PitchTrack, events: list[NoteEvent], raw: np.ndarray, smooth: np.ndarray,
             debug: dict, time_window: tuple[float, float] | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(track.time_s, raw, color="0.65", lw=.9, label="Raw cents")
    ax.plot(track.time_s, smooth, color="#126c80", lw=1.4, label="Smoothed cents")
    visible = [e for e in events if time_window is None or (e.end_s > time_window[0] and e.start_s < time_window[1])]
    detailed = len(visible) <= 80
    for e in visible:
        if e.pitch_class is not None:
            y = 100 * (12 * (e.octave or 0) + e.pitch_class)
            ax.hlines(y, e.start_s, e.end_s, color="#d15b24", lw=3)
            if detailed:
                ax.text((e.start_s + e.end_s) / 2, y+25, e.swara, ha="center", fontsize=8)
        else:
            ax.axvspan(e.start_s, e.end_s, color="0.92", zorder=-1)
    if detailed:
        for anchor in debug.get("anchors", []):
            if time_window is None or (anchor["end_s"] > time_window[0] and anchor["start_s"] < time_window[1]):
                ax.axvspan(anchor["start_s"], anchor["end_s"], color="#2e8b57", alpha=.08)
        for boundary in debug.get("boundaries", []):
            if time_window is None or time_window[0] <= boundary <= time_window[1]:
                ax.axvline(boundary, color="0.5", lw=.5, ls=":")
    if time_window is not None:
        ax.set_xlim(*time_window)
    ax.set(xlabel="Time (s)", ylabel="Cents relative to Sa", title="Pitch and swara events")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(out: str | Path, data: dict, track: PitchTrack, events: list[NoteEvent], raw: np.ndarray, smooth: np.ndarray):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcription.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "notation.txt").write_text(notation(events), encoding="utf-8")
    with (out / "notes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["start_s", "end_s", "pitch_class", "octave", "swara", "alternatives", "median_cents", "tuning_error_cents", "quality_score", "ornament"])
        writer.writeheader()
        for e in events:
            row = asdict(e)
            row["alternatives"] = "|".join(e.alternatives)
            writer.writerow(row)
    with (out / "contour.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "f0_hz", "voiced", "confidence"])
        for i, t in enumerate(track.time_s):
            writer.writerow([t, "" if not track.voiced[i] else track.f0_hz[i], int(track.voiced[i]),
                             "" if track.confidence is None or not np.isfinite(track.confidence[i]) else track.confidence[i]])
    plot_png(out / "pitch_plot.png", track, events, raw, smooth, data.get("debug", {}))
