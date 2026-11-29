from __future__ import annotations

from dataclasses import asdict
import csv
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from swara_transcribe.decoder import DecoderConfig, decode
from swara_transcribe.export import result_dict
from swara_transcribe.notation import normalize, notation, pitch_identity
from swara_transcribe.pitch import extractor, read_contour
from swara_transcribe.types import NoteEvent


@st.cache_data(show_spinner="Extracting pitch…")
def cached_track(file_bytes: bytes, suffix: str, extractor_name: str):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / ("input" + suffix)
        path.write_bytes(file_bytes)
        return read_contour(path) if suffix == ".csv" else extractor(extractor_name).extract(path)


def csv_bytes(events):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(asdict(events[0])) if events else list(NoteEvent.__dataclass_fields__))
    writer.writeheader()
    for event in events:
        row = asdict(event)
        row["alternatives"] = "|".join(row["alternatives"])
        writer.writerow(row)
    return buf.getvalue().encode()


st.set_page_config(page_title="Swara Transcribe", layout="wide")
st.title("Swara Transcribe")
st.caption("Approximate, editable swaras from a single singer. Pitch identities and quality scores are heuristic.")
uploaded = st.file_uploader("WAV, FLAC, MP3 or contour CSV", type=["wav", "flac", "mp3", "csv"])
if uploaded:
    suffix = Path(uploaded.name).suffix.lower()
    if suffix != ".csv":
        st.audio(uploaded)
    left, right = st.columns(2)
    with left:
        sa = st.number_input("Sa (Hz), manual", min_value=1.0, value=220.0, step=1.0)
        extractor_name = st.selectbox("Extractor", ["compiam", "pyin"], disabled=suffix == ".csv")
    with right:
        mode = st.selectbox("Decoder", ["contour", "quantize"])
        st.caption("Automatic tonic estimation is unavailable; enter Sa from a tuner or reference tone.")
    with st.expander("Advanced decoder settings"):
        bridge = st.slider("Bridge gap (ms)", 0, 100, 30)
        anchor = st.slider("Anchor minimum (ms)", 20, 200, 60)
        tolerance = st.slider("Anchor tolerance (cents)", 10, 80, 35)
    try:
        track = cached_track(uploaded.getvalue(), suffix, extractor_name)
        cfg = DecoderConfig(bridge_gap_ms=bridge, anchor_ms=anchor, anchor_tolerance_cents=tolerance)
        predictions, smooth, debug = decode(track, sa, mode, cfg)
        raw = normalize(track, sa)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=track.time_s, y=raw, name="Raw pitch", mode="lines", line=dict(color="gray", width=1)))
        fig.add_trace(go.Scatter(x=track.time_s, y=smooth, name="Smoothed pitch", mode="lines", line=dict(color="teal")))
        for e in predictions:
            if e.pitch_class is not None:
                y = 100 * (12 * e.octave + e.pitch_class)
                fig.add_trace(go.Scatter(x=[e.start_s, e.end_s], y=[y, y], mode="lines+text", text=["", e.swara],
                                         line=dict(color="orangered", width=4), showlegend=False))
            fig.add_vline(x=e.start_s, line_width=.5, line_dash="dot", line_color="gray")
        for a in debug["anchors"]:
            fig.add_vrect(x0=a["start_s"], x1=a["end_s"], fillcolor="green", opacity=.08, line_width=0)
        fig.update_layout(xaxis_title="Time (s)", yaxis_title="Cents relative to Sa", height=420)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Green spans are stable anchors. Gray boundaries mark decoded events; orange lines show proposed pitches.")
        st.subheader("Editable events")
        st.caption("Edit a swara to its displayed alternative, or change timing and octave. Original predictions remain above.")
        frame = pd.DataFrame([asdict(e) for e in predictions])
        frame["alternatives"] = frame["alternatives"].map(lambda names: " | ".join(names))
        with st.expander("Original predictions"):
            st.dataframe(frame, hide_index=True, use_container_width=True)
        edited = st.data_editor(frame, num_rows="fixed", hide_index=True, use_container_width=True,
                                disabled=["pitch_class", "alternatives", "median_cents", "tuning_error_cents", "quality_score", "ornament"])
        events = []
        for i, row in edited.iterrows():
            original = predictions[i]
            label = str(row["swara"])
            allowed = [original.swara] + original.alternatives
            if label not in allowed:
                raise ValueError(f"Row {i+1}: swara must be one of {allowed}")
            pc = original.pitch_class
            if pc is None and label not in ("REST", "UNKNOWN") and original.median_cents is not None:
                pc, inferred_octave, _, _, _ = pitch_identity(original.median_cents)
                octave = inferred_octave
            else:
                octave = None if pc is None else int(row["octave"])
            events.append(NoteEvent(float(row["start_s"]), float(row["end_s"]), pc,
                                    octave, label, original.alternatives, original.median_cents,
                                    original.tuning_error_cents, original.quality_score, original.ornament))
        for a, b in zip(events, events[1:]):
            if b.start_s < a.end_s or b.start_s < a.start_s:
                raise ValueError("Edited notes must be ordered and non-overlapping")
        st.code(notation(events))
        data = result_dict(track, events, raw, smooth, input_name=uploaded.name, sa_hz=sa,
                           tonic_source="manual", extractor="contour-csv" if suffix == ".csv" else extractor_name,
                           decoder=mode, config=asdict(cfg), warnings=["Edited events; verify against audio."], debug=debug)
        st.download_button("Download JSON", json.dumps(data, indent=2, allow_nan=False).encode(), "transcription.json")
        st.download_button("Download notes CSV", csv_bytes(events), "notes.csv")
        st.download_button("Download notation", notation(events).encode(), "notation.txt")
    except Exception as exc:
        st.error(str(exc))
