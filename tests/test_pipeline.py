import csv
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from swara_transcribe.decoder import decode
from swara_transcribe.evaluate import score
from swara_transcribe.notation import SWARAS, normalize, pitch_identity
from swara_transcribe.pitch import CompiamExtractor, compiam_array_to_track, read_contour
from swara_transcribe.types import PitchTrack


def make_track(cents, *, sa=220, hop=.01):
    c = np.asarray(cents, float)
    t = np.arange(len(c)) * hop
    v = np.isfinite(c)
    return PitchTrack(t, np.where(v, sa * 2 ** (c / 1200), np.nan), v)


def labels(events):
    return [e.swara for e in events]


def test_normalization_and_octaves():
    track = PitchTrack([0, .01, .02], [220, 440, 110], [True]*3)
    assert np.allclose(normalize(track, 220), [0, 1200, -1200])
    assert [pitch_identity(c)[:3] for c in normalize(track, 220)] == [(0, 0, "S"), (0, 1, "S"), (0, -1, "S")]
    assert pitch_identity(200)[3] == ["G1"]
    assert pitch_identity(300)[3] == ["R3"]
    assert [pitch_identity(k * 100)[2] for k in range(12)] == list(SWARAS)
    assert np.allclose(normalize(PitchTrack([0], [330], [True]), 220), normalize(PitchTrack([0], [660], [True]), 440))


def test_straight_notes_rests_and_short_note():
    track = make_track([0]*20 + [np.nan]*10 + [200]*3 + [np.nan]*10 + [300]*20)
    for mode in ("contour", "quantize"):
        events, _, _ = decode(track, 220, mode)
        assert labels(events) == ["S", "REST", "R2", "REST", "G2"]
        assert all(a.end_s <= b.start_s for a, b in zip(events, events[1:]))


def test_glide_fewer_spurious_notes():
    track = make_track([0]*20 + list(np.linspace(0, 400, 12)) + [400]*20)
    contour, _, _ = decode(track, 220, "contour")
    quant, _, _ = decode(track, 220, "quantize")
    assert labels(contour) == ["S", "G3"]
    assert len(contour) < len(quant)


def test_oscillation_and_ambiguity():
    track = make_track([0]*15 + [0, 90, 170, 90, 0, -80, -150, -80]*3 + [0]*15)
    contour, _, _ = decode(track, 220, "contour")
    quant, _, _ = decode(track, 220, "quantize")
    assert len(contour) < len(quant)
    assert labels(contour) == ["S"]
    assert contour[0].ornament == "oscillatory"
    unanchored = make_track([50, 150, 250, 150]*10)
    events, _, _ = decode(unanchored, 220, "contour")
    assert any(e.swara == "UNKNOWN" or (e.quality_score or 0) < .6 for e in events)


def test_invalid_pitch_and_irregular_time():
    track = PitchTrack([0, .01, .02, .04, .05], [220, 0, np.inf, 440, 440], [True]*5)
    assert labels(decode(track, 220, "quantize")[0]) == ["S", "REST", "S"] or "REST" in labels(decode(track, 220, "quantize")[0])
    with pytest.raises(ValueError):
        PitchTrack([0, 0], [220, 220], [True, True])


def test_large_timestamp_gap_and_repeated_pitch():
    t = np.r_[np.arange(0, .2, .01), np.arange(.5, .7, .01)]
    track = PitchTrack(t, np.full(len(t), 220), np.ones(len(t), bool))
    events, _, _ = decode(track, 220)
    assert labels(events) == ["S", "REST", "S"]
    assert events[1].start_s == pytest.approx(.2)
    # Without an observable break, two repeated notes are one continuous event.
    continuous = make_track([0]*40)
    assert labels(decode(continuous, 220)[0]) == ["S"]


def test_compiam_adapter():
    track = compiam_array_to_track([[0, 220], [.01, 0], [.02, 440]])
    assert track.voiced.tolist() == [True, False, True]
    assert track.confidence is None
    with pytest.raises(ValueError):
        compiam_array_to_track([[220, 0, 1]])


def test_compiam_wrapper_call(monkeypatch):
    calls = []
    class Model:
        def predict(self, path):
            calls.append(("predict", path))
            return [[0, 220], [.01, 0]]
    fake = types.SimpleNamespace(load_model=lambda name: (calls.append(("load_model", name)) or Model()))
    monkeypatch.setitem(sys.modules, "compiam", fake)
    track = CompiamExtractor().extract("example.wav")
    assert calls == [("load_model", "melody:ftanet-carnatic"), ("predict", "example.wav")]
    assert track.voiced.tolist() == [True, False]


def test_cli_demo_and_exports(tmp_path):
    out = tmp_path / "demo"
    result = subprocess.run([sys.executable, "-m", "swara_transcribe", "demo", "--out", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for mode in ("contour", "quantize"):
        base = out / mode
        assert {"transcription.json", "notes.csv", "notation.txt", "contour.csv", "pitch_plot.png"} <= {p.name for p in base.iterdir()}
        data = json.loads((base / "transcription.json").read_text())
        assert data["schema_version"] == "1.0"
        assert data["contour"][-1]["f0_hz"] is None
        assert (base / "pitch_plot.png").stat().st_size > 1000
    second = tmp_path / "second"
    again = subprocess.run([sys.executable, "-m", "swara_transcribe", "demo", "--out", str(second)], capture_output=True, text=True)
    assert again.returncode == 0
    assert (out / "contour" / "transcription.json").read_bytes() == (second / "contour" / "transcription.json").read_bytes()
    bad = subprocess.run([sys.executable, "-m", "swara_transcribe", "from-contour", "missing.csv", "--sa-hz", "220", "--out", str(out)], capture_output=True, text=True)
    assert bad.returncode != 0 and "not found" in bad.stderr
    invalid_sa = subprocess.run([sys.executable, "-m", "swara_transcribe", "from-contour", str(Path(__file__).parent / "fixtures" / "simple.csv"), "--sa-hz", "nan", "--out", str(out)], capture_output=True, text=True)
    assert invalid_sa.returncode != 0 and "Sa must" in invalid_sa.stderr


def test_csv_and_evaluation(tmp_path):
    path = tmp_path / "track.csv"
    path.write_text("time_s,f0_hz,voiced,confidence\n0,220,1,\n0.01,0,0,\n")
    track = read_contour(path)
    assert track.voiced.tolist() == [True, False]
    ref = [{"swara": "S", "pitch_class": 0, "octave": 0, "start_s": 0, "end_s": .2}]
    assert score(ref, ref)["swara_error_rate"] == 0
    assert score([], ref)["swara_error_rate"] is None
    assert score(ref, [{**ref[0], "swara": "R2", "pitch_class": 2}])["swara_error_rate"] == 1
