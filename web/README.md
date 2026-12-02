# Standalone listening interface

`demo.template.html` is the source, not the playable release. The research command embeds the real generated WAV audio and benchmark data into root `demo.html`. Open the generated file directly in a browser; there are no network calls, imports, remote fonts, or API dependencies.

## Embedding contract

Replace the single `__REMIXLAB_DATA__` token with JSON. It is inside `<script type="application/json" id="remixlab-data">`. Escape `<` as `\u003c` when serializing untrusted labels so text cannot terminate the script element.

Expected data:

- `sample_rate`: 16000.
- `drum_gain`: 0.25. The listening task is fixed at 25%; the desk independently allows 0–100%.
- `clips`: list of objects with `id`, `label`, `condition`, `seed`, `bpm`, and `audio`.
- `audio`: raw base64 PCM WAV strings named `original`, `target`, `median_harmonic`, `median_drums`, `learned_harmonic`, `learned_drums`, `median_remix`, `learned_remix`.
- `summary`: rows using `condition`, `method`, `harmonic_sdr_db`, `drum_sdr_db`, `remix_gain_db`. Several shorter metric aliases are supported. Missing values render as dashes, never invented results.

All audio buffers for a selected clip are decoded locally before controls unlock. A live remix starts two complementary sources at exactly the same AudioContext time. Drum gain changes ramp over 35 ms. All listening paths have a constant 0.8 master gain. Changing clips or methods stops and disconnects the current sources.

The blind test uses the exact embedded target and pre-rendered candidates at 25% drums. A cryptographic random bit selects the A/B mapping. A response unlocks after at least two seconds of each path, or a complete shorter clip. There is one response per assignment. Shuffle and clip changes clear listening exposure and reveal state. Responses remain in sessionStorage; if file-browser storage is unavailable, the page warns and keeps an in-memory fallback. Export downloads JSON locally and does not upload anything. There are no fabricated listener results.

## Verification

From the repository root:

```sh
python tests/browser_smoke.py
```

Use the project virtual environment on Windows: `.venv/Scripts/python.exe tests/browser_smoke.py`. Playwright is required for browser checks. The runner first uses its installed Chromium, then falls back to local Chrome or Edge on Windows. `REMIXLAB_BROWSER` overrides the executable path. `REMIXLAB_DEMO` overrides the generated demo path.

Static and missing-data/layout checks run without generated audio. Audio and response tests explicitly skip if `demo.html` has not been generated; they never create substitute audio. CI should generate the research output before running this suite. The browser suite checks playback state and scheduling, not whether a physical speaker produced sound. `window.RemixLab.snapshot()` is a read-only diagnostic interface used for audio-engine assertions; listening and voting interactions use the actual controls.
