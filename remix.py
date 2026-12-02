#!/usr/bin/env python3
"""Reproduce RemixLab, or locally turn drums down in a short WAV excerpt.

Research intentionally replaces its generated artifacts. The remix subcommand
never overwrites any existing file and never uploads the user's audio.
"""
import argparse
import json
import os
from pathlib import Path
import sys

# Bound small numeric workloads before importing NumPy/scikit-learn.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    """Run a reproducible experiment or a safe, gain-validated WAV conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    research = commands.add_parser("research", help="regenerate the fixed experiment and demo")
    research.add_argument("--output-dir", type=Path, default=ROOT,
                          help="directory for generated files (default: project root)")
    research.add_argument("--template", type=Path, default=ROOT / "web/demo.template.html")
    remix = commands.add_parser("remix", help="separate a WAV and change drum amplitude")
    remix.add_argument("input", type=Path)
    remix.add_argument("output", type=Path, help="new WAV filename; existing paths are refused")
    remix.add_argument("--drums", type=float, default=0.25, metavar="GAIN", help="amplitude gain from 0 to 4 (default: 0.25)")
    remix.add_argument("--method", choices=("median", "learned"), default="median")
    remix.add_argument("--model", type=Path, default=ROOT / "models/learned_mask.json",
                       help="safe JSON weights for --method learned")
    args = parser.parse_args(argv)
    try:
        if args.command == "research":
            from remixlab.research import run_research
            result = run_research(args.output_dir, args.template)
            print(json.dumps(result, indent=2, allow_nan=False))
            if not result["demo_written"]:
                print("Demo template missing; other artifacts are complete. Rerun when the template exists.", file=sys.stderr)
        else:
            import math
            if not math.isfinite(args.drums) or not 0 <= args.drums <= 4:
                raise ValueError("drum gain must be finite and between 0 and 4")
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError(f"output already exists: {args.output}")
            if args.input.resolve() == args.output.resolve():
                raise ValueError("input and output must be different paths")
            from remixlab.audio import read_wav, separate, remix_signal, write_wav
            from remixlab.model import MaskModel
            x = read_wav(args.input)
            model = MaskModel.load(args.model) if args.method == "learned" else None
            h, d = separate(x, args.method, model)
            y = remix_signal(h, d, args.drums)
            peak = max(1.0, float(max(abs(y))))
            write_wav(args.output, y)
            print(f"Wrote {args.output} ({len(y)} mono samples, 16000 Hz, PCM16; "
                  f"method={args.method}, drum gain={args.drums:g}, limiter attenuation={1 / peak:.6f})")
    except (ValueError, OSError, EOFError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
