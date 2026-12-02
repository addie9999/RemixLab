"""Independent checks for the release artifact verifier."""
from pathlib import Path
import importlib.util
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_verifier():
    path = ROOT / "tools" / "verify_artifacts.py"
    assert path.is_file(), "The release artifact verifier must exist"
    spec = importlib.util.spec_from_file_location("release_verifier", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records():
    # These are deliberately artificial unit-test fixtures, not reported results.
    return [dict(condition=condition, seed=str(seed), method=method,
                 harmonic_sdr_db="1.0", drum_sdr_db="2.0",
                 remix_gain_db="2.0", remix_sdr_db="8.0", untouched_sdr_db="6.0")
            for condition, seeds in [("held-out", range(100, 116)), ("stress", range(200, 216))]
            for seed in seeds for method in ["median", "learned"]]


def test_release_verifier_accepts_complete_disjoint_experiment():
    verifier = load_verifier()
    verifier.validate_metrics(records())


def test_release_verifier_rejects_nonfinite_measurements():
    verifier = load_verifier()
    rows = records()
    rows[0]["harmonic_sdr_db"] = "nan"
    with pytest.raises(ValueError, match="finite"):
        verifier.validate_metrics(rows)


def test_release_verifier_rejects_inconsistent_remix_gain():
    verifier = load_verifier()
    rows = records()
    rows[0]["remix_gain_db"] = "3.0"
    with pytest.raises(ValueError, match="identity"):
        verifier.validate_metrics(rows)


def test_verifier_command_rejects_missing_release_files(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "verify_artifacts.py"),
                             "--root", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode != 0, "A missing release must not pass CI"
    assert "missing" in result.stderr.lower()
