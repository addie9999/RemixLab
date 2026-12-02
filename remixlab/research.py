"""Frozen-split waveform evaluation and self-contained research artifacts."""
import base64
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import numpy as np
from .audio import separate, remix_signal, synth_loop, wav_bytes, SAMPLE_RATE
from .model import train_model

DRUM_GAIN = 0.25


def sdr(reference, estimate):
    """Absolute waveform SDR, not scale-invariant SDR or BSS Eval SDR.

    An energy floor of 1e-20 makes exact reconstruction finite without altering
    ordinary nonzero-error measurements. Gain errors are not projected away.
    """
    reference, estimate = np.asarray(reference), np.asarray(estimate)
    if reference.shape != estimate.shape or not np.isfinite(reference).all() or not np.isfinite(estimate).all():
        raise ValueError("SDR requires matching finite arrays")
    return float(10 * np.log10(max(float(np.sum(reference ** 2)), 1e-20) /
                              max(float(np.sum((reference - estimate) ** 2)), 1e-20)))


def evaluate_loop(loop, model):
    """Evaluate two frozen separators against known stems and the remix target."""
    target = remix_signal(loop.harmonic, loop.drums, DRUM_GAIN)
    untouched = sdr(target, loop.mixture)
    rows = []
    for method in ("median", "learned"):
        h, d = separate(loop.mixture, method, model)
        remix_sdr = sdr(target, remix_signal(h, d, DRUM_GAIN))
        rows.append({"condition": loop.condition, "seed": loop.seed, "bpm": loop.bpm,
                     "method": method, "harmonic_sdr_db": sdr(loop.harmonic, h),
                     "drum_sdr_db": sdr(loop.drums, d), "remix_sdr_db": remix_sdr,
                     "untouched_sdr_db": untouched, "remix_gain_db": remix_sdr - untouched})
    return rows


def _json_write(path, data):
    """Use stable keys and reject nonfinite numbers in generated JSON."""
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _summarize(rows):
    """Compute clip-level means and paired target-SDR winners without rounding."""
    metrics = ("harmonic_sdr_db", "drum_sdr_db", "remix_sdr_db", "untouched_sdr_db", "remix_gain_db")
    means, counts = [], {}
    for condition in ("held-out", "stress"):
        counts[condition] = {"median": 0, "learned": 0, "tie": 0}
        for method in ("median", "learned"):
            selected = [r for r in rows if r["condition"] == condition and r["method"] == method]
            means.append({"condition": condition, "method": method, "n_clips": len(selected),
                          **{m: float(np.mean([r[m] for r in selected])) for m in metrics}})
        seeds = sorted({r["seed"] for r in rows if r["condition"] == condition})
        for seed in seeds:
            pair = {r["method"]: r["remix_sdr_db"] for r in rows if r["condition"] == condition and r["seed"] == seed}
            delta = pair["median"] - pair["learned"]
            winner = "tie" if abs(delta) <= 1e-9 else ("median" if delta > 0 else "learned")
            counts[condition][winner] += 1
    totals = {method: sum(c[method] for c in counts.values()) for method in ("median", "learned", "tie")}
    return {"summary": means, "winner_counts": totals, "winner_counts_by_condition": counts,
            "n_rows": len(rows), "n_test_clips": len(rows) // 2, "drum_gain": DRUM_GAIN,
            "winner_metric": "paired remix_sdr_db; ties within 1e-9 dB"}


def _export_clip(loop, model, root):
    """Export references and both separators, embedding only listening tracks."""
    tracks = {"original": loop.mixture, "harmonic": loop.harmonic, "drums": loop.drums,
              "target": remix_signal(loop.harmonic, loop.drums, DRUM_GAIN)}
    for method in ("median", "learned"):
        h, d = separate(loop.mixture, method, model)
        tracks[method + "_harmonic"] = h
        tracks[method + "_drums"] = d
        tracks[method + "_remix"] = remix_signal(h, d, DRUM_GAIN)
    # Preserve relative level across all versions of this clip, even if a stem peaks above 1.
    common_peak = max(1.0, *(float(np.max(np.abs(x))) for x in tracks.values()))
    folder = root / "audio" / loop.condition
    folder.mkdir(parents=True, exist_ok=True)
    encoded = {}
    for name, x in tracks.items():
        data = wav_bytes(x / common_peak)
        (folder / (name + ".wav")).write_bytes(data)
        if name not in ("harmonic", "drums"):
            encoded[name] = base64.b64encode(data).decode("ascii")
    return {"id": loop.condition, "label": "Held-out loop" if loop.condition == "held-out" else "Stress loop",
            "condition": loop.condition, "seed": loop.seed, "bpm": loop.bpm,
            "audio": encoded, "export_attenuation": 1.0 / common_peak}


def _metadata(model):
    """Capture fixed generation, transforms, splits, dependencies and code hashes."""
    package = Path(__file__).parent
    return {
        "project": "RemixLab", "version": "1.0.0",
        "python": sys.version, "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "scikit-learn")},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))},
        "splits": {"train": list(range(32)), "held-out": list(range(100, 116)), "stress": list(range(200, 216))},
        "generator": {"version": "1.0.0", "rng": "numpy.default_rng/PCG64",
                      "beats": 8, "bpm_integers": [95, 140], "note_events": 16, "drum_events": 16,
                      "root_midi_choices": [45, 48, 50, 52, 55, 57], "scale_semitones": [0, 3, 5, 7, 10, 12],
                      "pitched_partials": 5, "partial_amplitude_exponent": 1.5, "attack_seconds": 0.004,
                      "note_decay_seconds": {"train_and_held-out": 0.55, "stress": 0.065},
                      "note_length_beats": {"train_and_held-out": 2.2, "stress": 0.9},
                      "hat_decay_seconds": 0.022, "kick_decay_seconds": 0.11, "snare_decay_seconds": 0.07,
                      "stress_ring_hz_range": [180, 650], "stress_ring_decay_seconds": 0.28,
                      "stress_ring_amplitude": 0.20, "mixture_peak_ceiling": 0.85,
                      "provenance": "Original procedural synthesis; no samples or pretrained audio models",
                      "exact_parameters": "remixlab/audio.py; source hash recorded above"},
        "settings": {"sample_rate": SAMPLE_RATE, "n_fft": 512, "hop": 128, "window": "periodic Hann",
                     "boundary": "zero padded", "median_width": 17, "feature_median_widths": [17, 5],
                     "median_boundary": "reflect", "mask_power": 2, "drum_gain": DRUM_GAIN,
                     "mixture_consistency": "drums = mixture - harmonic", "sdr_energy_floor": 1e-20,
                     "evaluation_precision": "float64, before WAV quantization or export limiting",
                     "audio_export": "mono PCM16, common per-clip attenuation if needed; peak <= 32767"},
        "model": model.metadata,
        "protocol": "Fixed seeds, generator, features and alpha; no fitting or tuning on evaluation clips",
    }


def _report(summary):
    """Report measured outcomes without treating synthetic fidelity as preference."""
    lines = ["# RemixLab reproducible experiment", "", "## Protocol", "",
             "32 training seeds (0–31); 16 held-out seeds (100–115); 16 stress seeds (200–215). "
             "All are original eight-beat mono loops at 16 kHz. Ridge alpha=10 and all generator settings "
             "are fixed before evaluation. Feature normalization uses only sampled training bins. "
             "No evaluation-loop samples enter the fit. Full settings and source hashes: metadata.json.", "",
             "## Results", "", "Clip-level means in dB; higher is better. No alignment, gain projection, "
             "or source permutation is fitted during absolute waveform SDR scoring. "
             "The target is true harmonic + 0.25 × true drums; untouched is the input mixture.", "",
             "| Condition | Method | Pitched SDR | Drum SDR | Target remix SDR | Untouched SDR | Remix gain |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary["summary"]:
        lines.append("| {condition} | {method} | {harmonic_sdr_db:.3f} | {drum_sdr_db:.3f} | {remix_sdr_db:.3f} | {untouched_sdr_db:.3f} | {remix_gain_db:.3f} |".format(**row))
    winners = summary["winner_counts"]
    lines += ["", f"Paired target-remix SDR winners across 32 test loops: median **{winners['median']}**, "
              f"learned **{winners['learned']}**, ties **{winners['tie']}** (tolerance 1e-9 dB).", "",
              "## Why drum SDR and remix gain match", "",
              "With mixture-consistent estimates, remix error = (gain − 1) × drum estimation error. "
              "The untouched-input error is (gain − 1) × true drums. The common squared factor cancels "
              "in the SDR difference, so remix gain equals drum SDR. These columns are not independent evidence.", "",
              "## Limitations", "",
              "- All splits share one procedural generator. Unseen random seeds are not unseen genres, instruments, tracks or performers; no real-music generalization is established.",
              "- Stress changes note decay and drum ringing together. The design cannot attribute an effect to either change independently.",
              "- Mixture-phase masks cannot recover phase cancellation or bins absent from the mixture. Fast pitched attacks may be mistaken for drums; ringing drums may be mistaken for pitched energy.",
              "- A five-feature ridge regressor is intentionally constrained; this is not a comparison with modern neural separators. Training-bin subsampling and the generator define the task.",
              "- Absolute waveform SDR measures gain-sensitive fidelity, not groove, musicality or listener preference. No human listening results have been collected.",
              "- The demo uses two preselected seeds (100 and 200), not representative cherry-picked winners. Metrics cover all 32 test clips. WAVs are PCM16 listening copies; evaluation uses unquantized float64 arrays.",
              "- No confidence interval or population-level significance claim is made. Future work needs development-only tuning, independently varied stress factors, more seeds, consented listeners and permission-cleared real stems.", "",
              "## Reproduce", "", "```sh", "python remix.py research", "python -m pytest tests/", "```", "",
              "The research command regenerates its own outputs. The separate remix command never overwrites an existing path. "
              "JSON weights contain no pickle or executable objects. The standalone demo contains base64 WAVs and requires no network.", ""]
    return "\n".join(lines)


def run_research(output_dir=".", template_path=None):
    """Regenerate the fixed experiment and artifacts, with optional demo template.

    Existing generated research outputs are replaced intentionally. User-provided
    WAV remix output is handled separately with exclusive creation.
    """
    root = Path(output_dir)
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)
    model = train_model()
    model.save(root / "models/learned_mask.json")
    rows = []
    for condition, seeds in (("held-out", range(100, 116)), ("stress", range(200, 216))):
        for seed in seeds:
            rows.extend(evaluate_loop(synth_loop(seed, condition), model))
    with (root / "results/metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = _summarize(rows)
    _json_write(root / "results/summary.json", summary)
    _json_write(root / "results/metadata.json", _metadata(model))
    (root / "results/report.md").write_text(_report(summary), encoding="utf-8")
    clips = [_export_clip(synth_loop(seed, condition), model, root)
             for seed, condition in ((100, "held-out"), (200, "stress"))]
    template = Path(template_path) if template_path is not None else Path(__file__).resolve().parents[1] / "web/demo.template.html"
    demo_written = False
    if template.is_file():
        text = template.read_text(encoding="utf-8")
        if text.count("__REMIXLAB_DATA__") != 1:
            raise ValueError("demo template must contain exactly one __REMIXLAB_DATA__ marker")
        payload = {"sample_rate": SAMPLE_RATE, "drum_gain": DRUM_GAIN, "clips": clips, "summary": summary["summary"]}
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
        (root / "demo.html").write_text(text.replace("__REMIXLAB_DATA__", encoded), encoding="utf-8")
        demo_written = True
    return {"output_dir": str(root.resolve()), "n_rows": len(rows), "summary": summary["summary"],
            "winner_counts": summary["winner_counts"], "demo_written": demo_written}
