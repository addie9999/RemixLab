"""Validate the experiment's public per-clip measurements independently."""
import argparse
import csv
from pathlib import Path
import math
import sys


def validate_metrics(rows):
    """Require both separators on exactly the seed-disjoint evaluation sets."""
    expected = {(condition, seed, method)
                for condition, seeds in [("held-out", range(100, 116)), ("stress", range(200, 216))]
                for seed in seeds for method in ("median", "learned")}
    actual = {(row["condition"], int(row["seed"]), row["method"]) for row in rows}
    if len(rows) != 64 or actual != expected:
        raise ValueError("Expected 64 unique measurements: both methods on 16 held-out and 16 stress seeds")
    for row in rows:
        for key in ("harmonic_sdr_db", "drum_sdr_db", "remix_gain_db", "remix_sdr_db", "untouched_sdr_db"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"Measurement {key} must be finite")
        gain = float(row["remix_gain_db"])
        if not math.isclose(gain, float(row["drum_sdr_db"]), abs_tol=1e-5, rel_tol=0):
            raise ValueError("Mixture-consistency identity failed: remix gain must equal drum SDR")
        if not math.isclose(gain, float(row["remix_sdr_db"]) - float(row["untouched_sdr_db"]), abs_tol=1e-5, rel_tol=0):
            raise ValueError("Target-SDR gain identity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        for name in ("demo.html", "models/learned_mask.json", "results/metrics.csv", "results/summary.json", "results/report.md"):
            if not (args.root / name).is_file():
                raise ValueError(f"Missing release file: {name}")
        with (args.root / "results/metrics.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        validate_metrics(rows)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Artifact verification failed: {exc}", file=sys.stderr)
        return 1
    print("Verified 64 unique clip/method rows, disjoint evaluation seeds, finite scores and both SDR identities.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
