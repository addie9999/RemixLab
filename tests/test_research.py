"""Research split, safe model format and end-to-end artifact contracts."""
import importlib.util
import json
import numpy as np
import pytest
from remixlab.audio import synth_loop, stft, separate


def test_absolute_sdr_preserves_gain_error_and_remix_identity():
    assert importlib.util.find_spec("remixlab.research") is not None, "evaluation not implemented"
    from remixlab.research import sdr, evaluate_loop
    reference = np.ones(512)
    assert sdr(reference, 2 * reference) == pytest.approx(0, abs=1e-10)
    assert sdr(reference, reference) > 100
    loop = synth_loop(100)
    model = __import__("remixlab.model", fromlist=["train_model"]).train_model([0], 100)
    rows = evaluate_loop(loop, model)
    assert len(rows) == 2
    assert {r["method"] for r in rows} == {"median", "learned"}
    for row in rows:
        assert row["remix_gain_db"] == pytest.approx(row["remix_sdr_db"] - row["untouched_sdr_db"])
        assert row["remix_gain_db"] == pytest.approx(row["drum_sdr_db"], abs=1e-7)
        assert row["condition"] == "held-out" and row["seed"] == 100


def test_research_builds_64_rows_safe_weights_audio_and_standalone_data(tmp_path):
    import csv
    import base64
    from remixlab import research
    assert hasattr(research, "run_research"), "artifact pipeline not implemented"
    template = tmp_path / "template.html"
    template.write_text('<!doctype html><script id="data" type="application/json">__REMIXLAB_DATA__</script>', encoding="utf-8")
    out = tmp_path / "output"
    result = research.run_research(out, template)
    with (out / "results/metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 64
    assert len({(r["condition"], r["seed"], r["method"]) for r in rows}) == 64
    assert {int(r["seed"]) for r in rows} == set(range(100, 116)) | set(range(200, 216))
    summary = json.loads((out / "results/summary.json").read_text())
    assert len(summary["summary"]) == 4
    assert sum(summary["winner_counts"].values()) == 32
    metadata = json.loads((out / "results/metadata.json").read_text())
    assert metadata["splits"]["train"] == list(range(32))
    assert metadata["generator"]["version"] == "1.0.0"
    assert metadata["settings"]["n_fft"] == 512
    assert metadata["settings"]["hop"] == 128
    assert (out / "models/learned_mask.json").is_file()
    assert len(list((out / "audio").rglob("*.wav"))) == 20
    assert "Limitations" in (out / "results/report.md").read_text()
    demo = (out / "demo.html").read_text()
    payload = json.loads(demo.split('application/json">')[1].split('</script>')[0])
    assert payload["sample_rate"] == 16000 and payload["drum_gain"] == 0.25
    assert len(payload["clips"]) == 2 and len(payload["summary"]) == 4
    for clip in payload["clips"]:
        assert len(clip["audio"]) == 8
        for encoded in clip["audio"].values():
            assert base64.b64decode(encoded).startswith(b"RIFF")
    assert result["demo_written"] is True


def test_ridge_train_only_normalization_and_safe_roundtrip(tmp_path):
    assert importlib.util.find_spec("remixlab.model") is not None, "ridge model not implemented"
    from remixlab.model import train_model, MaskModel, features
    model = train_model(seeds=[0, 1], max_bins=500)
    assert model.metadata["training_seeds"] == [0, 1]
    assert model.metadata["sampled_bins"] <= 1000
    assert model.metadata["feature_names"] == list(model.feature_names)
    assert features(stft(synth_loop(100).mixture)).shape[-1] == 5
    assert np.all(model.scale > 0)
    assert np.any(np.abs(model.mean) > 0)
    z = stft(synth_loop(100).mixture)
    mask = model.predict_mask(z)
    assert np.isfinite(mask).all()
    assert np.all((mask >= 0) & (mask <= 1))
    path = tmp_path / "weights.json"
    model.save(path)
    payload = json.loads(path.read_text())
    assert payload["schema_version"] == 1
    loaded = MaskModel.load(path)
    np.testing.assert_array_equal(loaded.predict_mask(z), mask)
    h, d = separate(synth_loop(100).mixture, "learned", loaded)
    np.testing.assert_allclose(h + d, synth_loop(100).mixture, atol=1e-14)
    with pytest.raises(ValueError, match="training"):
        train_model(seeds=[100], max_bins=10)
    payload["scale"][0] = 0
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        MaskModel.load(path)
