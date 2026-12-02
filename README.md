# RemixLab

A reproducible audio-ML experiment and an offline listening room. Can a listener turn down drums without dulling the attack of the surrounding notes?

RemixLab compares median-filter harmonic/percussive separation with a small supervised ridge mask, evaluates both against known original stems, and makes their differences audible. The simpler baseline wins here; the project reports that outcome rather than hiding it.

![RemixLab listening room with waveform, method selection and live drum-level control](docs/listening-room.png)

## Listen in a minute

**[Open the live listening room](https://addie9999.github.io/RemixLab/demo.html)** — or download it for fully offline use:

1. Download the repository ZIP with **Code → Download ZIP** and extract it.
2. Open **demo.html** in a desktop browser. No installation, network, account or API key is needed.
3. Choose the held-out or stress loop and a method, then press **Play remix**. Move the drum slider while it plays.

At 100% drums, the two estimated components reconstruct the original mixture, up to PCM quantization. At 0%, you hear what the separator classified as pitched material. The 25% setting is the research task. The browser applies the same comfortable 0.8 output gain to every listening path.

In the blind test, compare the exact target remix with anonymous versions A and B. Listen to at least two seconds of each to unlock a vote; choose the closer version or no preference. Labels are revealed only after voting. Shuffle starts a fresh randomized assignment. Responses remain in this browser session; **export the JSON before closing the tab**. If session storage is blocked, the page warns that responses exist only in memory. Nothing is uploaded.

## Included

- Original deterministic synthesis with separate pitched and drum reference stems.
- A SciPy median-filter HPSS baseline and an inspectable five-feature learned mask.
- Train-only normalization, numeric JSON weights, fixed splits and reproducible evaluation.
- A standalone Web Audio mix desk, real waveform display and blind-test response export.
- A local WAV remix CLI with resampling, clipping protection and overwrite refusal.
- Regression tests and cross-platform GitHub Actions verification.

## Research question and method

**Task.** For a mono mixture `x = h + d`, estimate pitched and drum components so drum amplitude can change independently. The experiment uses drum gain `g = 0.25` (about −12 dB). The exact reference remix is `h + 0.25*d`.

**Data.** All audio is synthesized in this repository, with no artist recordings, external samples or pretrained models. Eight-beat loops at 16 kHz vary tempo, key, note choice, phase, hit intensity and mix balance.

| Split | Seeds | Loops | Purpose |
|---|---|---:|---|
| Training | 0–31 | 32 | Fit the regressor and feature normalization |
| Held-out | 100–115 | 16 | Evaluate on unseen seeds |
| Stress | 200–215 | 16 | Unseen seeds with faster pitched decay and ringing percussion |

All splits share one generator. Unseen seeds are not evidence of generalization to real recordings, genres or performers. The two demo excerpts are fixed seeds 100 and 200, not examples chosen after comparing outcomes.

**Baseline.** A periodic Hann STFT uses 512-sample windows and a 128-sample hop. A 17-frame time median emphasizes sustained energy; a 17-bin frequency median emphasizes broadband transients. Their squared magnitudes produce a soft harmonic mask. This independent SciPy implementation follows the [median-filter HPSS approach](https://librosa.org/doc/0.11.0/generated/librosa.decompose.hpss.html).

**Learned method.** A ridge regressor with fixed regularization (`alpha=10`) predicts the clipped log ratio of true pitched to drum power. Its five input features are local log-magnitude ratios at median widths 17 and 5, plus frequency. Up to 5,000 active time-frequency bins per training loop are sampled without replacement. Normalization is fitted only on training bins. A sigmoid converts predictions to a soft mask. This is a small supervised model, **not a neural network**.

Both methods use mixture phase. The drum estimate is `mixture - estimated_pitched`, making the estimates mixture-consistent. Settings, training-bin counts, dependency versions and source hashes are recorded in [results/metadata.json](results/metadata.json) and [models/learned_mask.json](models/learned_mask.json).

## Measured results

These values come from running the committed implementation, not from the earlier README-only draft. Values are arithmetic means of clip-level decibels; higher is better. Absolute waveform SDR preserves gain error—it is not SI-SDR. Evaluation uses float64 waveforms before WAV quantization or export limiting.

| Evaluation set | Method | Pitched SDR | Drum SDR | Target remix SDR | Remix gain |
|---|---|---:|---:|---:|---:|
| Held-out, 16 loops | Median filter | 10.06 | 2.69 | 12.61 | +2.69 |
| Held-out, 16 loops | Learned mask | 8.80 | 1.42 | 11.35 | +1.42 |
| Stress, 16 loops | Median filter | −6.68 | 0.94 | −2.83 | +0.94 |
| Stress, 16 loops | Learned mask | −7.13 | 0.49 | −3.28 | +0.49 |

The median filter gives the higher target-remix SDR on **32 of 32** evaluation loops and is the default in the interface and CLI. Both methods improve mean target SDR over leaving the mixture untouched in both conditions. That is a relative improvement, not a claim of good isolation: both methods have negative mean pitched SDR in the stress condition, and mean stress remix SDR remains negative.

**Why two columns match.** With mixture-consistent estimates, remix error is `(g - 1)*(d_hat - d)`; the untouched-mixture error is `(1 - g)*d`. The common gain factor cancels in the SDR difference. Drum SDR and remix gain therefore agree by construction and are one piece of evidence, not independent successes.

**Interpretation.** Sustained-versus-transient structure is useful in the ordinary generator but less reliable for plucked notes and ringing drums. Changing both sounds together is a confound: this experiment cannot attribute the stress-set drop to either factor alone. The learned method does not outperform the baseline. No model selection or tuning uses the evaluation clips.

**Musicality.** Waveform fidelity does not measure artistic preference or groove. The listening interface is ready to collect responses, but this repository reports **no human preference results** and makes no statistical-significance claim. Randomizing A/B identity is not full counterbalancing of listening order.

See the [generated report](results/report.md), [all 64 per-method rows](results/metrics.csv), [machine-readable summary](results/summary.json) and [evaluation protocol and limitations](docs/EVALUATION.md).

## Reproduce

Tested locally with Python 3.13 and pinned NumPy, SciPy and scikit-learn dependencies.

```sh
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python remix.py research
```

On Windows, use `py -3.13 -m venv .venv`, then `.venv\Scripts\activate`. On macOS/Linux, use `source .venv/bin/activate`.

The research command regenerates numeric weights, 64 evaluation rows, summaries, metadata, 20 example WAVs and the standalone demo. It intentionally replaces its generated research artifacts. To keep the committed outputs untouched:

```sh
python remix.py research --output-dir ./reproduced
```

No downloaded data or training service is required. Generated audio is mono 16-bit PCM at 16 kHz; versions of each excerpt share a common attenuation if any exported stem would exceed full scale.

### Remix your own short WAV

```sh
python remix.py remix audio/held-out/original.wav my-remix.wav --drums 0.25 --method median
python remix.py remix audio/held-out/original.wav learned-remix.wav --drums 0.25 --method learned
```

The CLI accepts PCM or floating-point WAV, downmixes stereo to mono, and resamples to 16 kHz. Input must contain at least 512 samples after resampling. It rejects NaN/infinity, unsupported channel counts and invalid gains. Drum gain accepts finite values from 0 to 4; values above 1 boost drums. Peaks above full scale are attenuated and the attenuation is reported. Processing stays local. Existing output paths are refused—choose a new filename for each run. This prototype is intended for short excerpts, not streaming or full-length multitrack production.

### Verify

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python tools/verify_artifacts.py
python -m playwright install chromium
python tests/browser_smoke.py
```

The browser suite exercises the generated page under `file://`: both clips and methods, synchronized stems, slider endpoints, cleanup, vote gating/reveal/export, reload persistence, unavailable storage, mobile layouts, zero network requests and zero JavaScript errors. On Windows it can also use an installed Chrome or Edge. Audio tests run on Windows and Linux in GitHub Actions; a separate job rebuilds the experiment and exercises the browser.

## Repository map

```text
remix.py                    Research and local-remix command-line interface
remixlab/audio.py           Original synthesis, WAV I/O and median separator
remixlab/model.py           Features, train-only normalization and JSON ridge model
remixlab/research.py        Evaluation, provenance and artifact generation
web/demo.template.html     Offline listening-room source
models/learned_mask.json    Numeric fitted model, no pickle
results/                    Per-clip measurements, summary, report and metadata
audio/                      Two examples with true stems and both estimates
tests/                      Python regression and browser checks
tools/verify_artifacts.py   Independent release/metric checks
demo.html                   Ready-to-open self-contained listening room
```

## Permissions and next experiment

The bundled audio is original procedural synthesis. Before adding real recordings, obtain permission for processing and separate permission for public demo redistribution; record the contributor, permitted uses and required attribution. Reserve whole tracks and performers for evaluation to reduce train/test overlap.

Next, vary note envelope and percussion decay independently on a development set. Test a small temporal convolutional mask for attack/decay cues that the current regressor misses, then freeze it before evaluating fresh seeds and permission-cleared real stems. For a listener study, obtain informed consent, use more excerpts, counterbalance order, and report results by listener and clip. Ask whether drum bleed, softened attacks or groove changes influenced each choice.
