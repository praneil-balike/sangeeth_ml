from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import math

from .decoder import DecoderConfig, decode
from .export import result_dict, write_outputs
from .notation import normalize, notation
from .pitch import extractor, read_contour
from .synthetic import simple_track


def run_pipeline(track, *, input_name: str, sa_hz: float, source: str, decoder: str, out: Path,
                 config: DecoderConfig, tonic_source: str = "manual"):
    events, smooth, debug = decode(track, sa_hz, decoder, config)
    raw = normalize(track, sa_hz)
    warnings = ["Pitch identities and quality scores are heuristic; verify against the recording."]
    if tonic_source != "manual":
        warnings.append("Sa was estimated automatically; check it against a reference tone and rerun from contour.csv if needed.")
    data = result_dict(track, events, raw, smooth, input_name=input_name, sa_hz=sa_hz,
                       tonic_source=tonic_source, extractor=source, decoder=decoder,
                       config=asdict(config), warnings=warnings, debug=debug)
    write_outputs(out, data, track, events, raw, smooth)
    return events


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="swara_transcribe")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("transcribe", "from-contour", "demo"):
        p = sub.add_parser(command)
        if command != "demo":
            p.add_argument("input")
            p.add_argument("--sa-hz", type=float, required=True)
        if command == "transcribe":
            p.add_argument("--extractor", choices=["compiam", "pyin"], default="compiam")
        p.add_argument("--decoder", choices=["contour", "quantize"], default="contour")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--bridge-gap-ms", type=float, default=30)
        p.add_argument("--anchor-ms", type=float, default=60)
        p.add_argument("--anchor-tolerance-cents", type=float, default=35)
    args = parser.parse_args(argv)
    try:
        cfg = DecoderConfig(bridge_gap_ms=args.bridge_gap_ms, anchor_ms=args.anchor_ms,
                            anchor_tolerance_cents=args.anchor_tolerance_cents)
        if args.command == "demo":
            track = simple_track()
            for mode in ("contour", "quantize"):
                out = args.out / mode
                events = run_pipeline(track, input_name="synthetic", sa_hz=220, source="synthetic",
                                      decoder=mode, out=out, config=cfg)
                print(f"{mode}: {notation(events).strip()} -> {out}")
            return 0
        if not math.isfinite(args.sa_hz) or args.sa_hz <= 0:
            raise ValueError("Sa must be a finite positive frequency in Hz")
        path = Path(args.input)
        if not path.is_file():
            raise ValueError(f"Input file not found: {path}")
        if args.command == "from-contour":
            track, source = read_contour(path), "contour-csv"
        else:
            if path.suffix.lower() not in (".wav", ".flac", ".mp3"):
                raise ValueError("Audio input must be WAV, FLAC, or MP3")
            track, source = extractor(args.extractor).extract(path), args.extractor
        events = run_pipeline(track, input_name=path.name, sa_hz=args.sa_hz,
                              source=source, decoder=args.decoder, out=args.out, config=cfg)
        print(notation(events).strip())
        print(f"Wrote {args.out}")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
