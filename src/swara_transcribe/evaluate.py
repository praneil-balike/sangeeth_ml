from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_notes(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        return data["notes"] if isinstance(data, dict) else data
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def tokens(notes: list[dict], *, include_rests=False, include_octave=True, pitch_class_only=False):
    out = []
    for n in notes:
        if n["swara"] == "REST" and not include_rests:
            continue
        if pitch_class_only and n.get("pitch_class") not in (None, "", "None"):
            key = int(n["pitch_class"])
        else:
            key = n["swara"]
        if include_octave and n.get("octave") not in (None, "", "None"):
            key = (key, int(n["octave"]))
        out.append(key)
    return out


def edit_distance(reference, predicted):
    dp = list(range(len(predicted) + 1))
    for i, a in enumerate(reference, 1):
        nxt = [i]
        for j, b in enumerate(predicted, 1):
            nxt.append(min(nxt[-1] + 1, dp[j] + 1, dp[j-1] + (a != b)))
        dp = nxt
    return dp[-1]


def score(reference: list[dict], predicted: list[dict], *, include_rests=False, include_octave=True,
          pitch_class_only=False, tolerance_s: float | None = None):
    ref = tokens(reference, include_rests=include_rests, include_octave=include_octave, pitch_class_only=pitch_class_only)
    pred = tokens(predicted, include_rests=include_rests, include_octave=include_octave, pitch_class_only=pitch_class_only)
    distance = edit_distance(ref, pred)
    result = {"reference_notes": len(ref), "predicted_notes": len(pred), "edit_distance": distance,
              "swara_error_rate": None if not ref else distance / len(ref),
              "rests_count": include_rests, "octaves_count": include_octave,
              "pitch_class_only": pitch_class_only}
    if tolerance_s is not None:
        # Ordered exact-token matches only; transparent, conservative timing metric.
        valid_ref = [n for n in reference if include_rests or n["swara"] != "REST"]
        valid_pred = [n for n in predicted if include_rests or n["swara"] != "REST"]
        matches = [(r, p) for r, p in zip(valid_ref, valid_pred)
                   if tokens([r], include_rests=True, include_octave=include_octave, pitch_class_only=pitch_class_only)
                   == tokens([p], include_rests=True, include_octave=include_octave, pitch_class_only=pitch_class_only)]
        result["timed_ordered_matches"] = len(matches)
        result["onset_accuracy"] = None if not matches else sum(abs(float(r["start_s"])-float(p["start_s"])) <= tolerance_s for r,p in matches) / len(matches)
        result["offset_accuracy"] = None if not matches else sum(abs(float(r["end_s"])-float(p["end_s"])) <= tolerance_s for r,p in matches) / len(matches)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("--include-rests", action="store_true")
    p.add_argument("--ignore-octave", action="store_true")
    p.add_argument("--pitch-class-only", action="store_true")
    p.add_argument("--tolerance-s", type=float)
    args = p.parse_args(argv)
    print(json.dumps(score(load_notes(args.reference), load_notes(args.prediction),
                           include_rests=args.include_rests, include_octave=not args.ignore_octave,
                           pitch_class_only=args.pitch_class_only, tolerance_s=args.tolerance_s), indent=2))


if __name__ == "__main__":
    main()
