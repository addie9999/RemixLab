# RemixLab reproducible experiment

## Protocol

32 training seeds (0–31); 16 held-out seeds (100–115); 16 stress seeds (200–215). All are original eight-beat mono loops at 16 kHz. Ridge alpha=10 and all generator settings are fixed before evaluation. Feature normalization uses only sampled training bins. No evaluation-loop samples enter the fit. Full settings and source hashes: metadata.json.

## Results

Clip-level means in dB; higher is better. No alignment, gain projection, or source permutation is fitted during absolute waveform SDR scoring. The target is true harmonic + 0.25 × true drums; untouched is the input mixture.

| Condition | Method | Pitched SDR | Drum SDR | Target remix SDR | Untouched SDR | Remix gain |
|---|---|---:|---:|---:|---:|---:|
| held-out | median | 10.062 | 2.687 | 12.612 | 9.925 | 2.687 |
| held-out | learned | 8.797 | 1.423 | 11.348 | 9.925 | 1.423 |
| stress | median | -6.676 | 0.941 | -2.829 | -3.769 | 0.941 |
| stress | learned | -7.127 | 0.490 | -3.280 | -3.769 | 0.490 |

Paired target-remix SDR winners across 32 test loops: median **32**, learned **0**, ties **0** (tolerance 1e-9 dB).

## Why drum SDR and remix gain match

With mixture-consistent estimates, remix error = (gain − 1) × drum estimation error. The untouched-input error is (gain − 1) × true drums. The common squared factor cancels in the SDR difference, so remix gain equals drum SDR. These columns are not independent evidence.

## Limitations

- All splits share one procedural generator. Unseen random seeds are not unseen genres, instruments, tracks or performers; no real-music generalization is established.
- Stress changes note decay and drum ringing together. The design cannot attribute an effect to either change independently.
- Mixture-phase masks cannot recover phase cancellation or bins absent from the mixture. Fast pitched attacks may be mistaken for drums; ringing drums may be mistaken for pitched energy.
- A five-feature ridge regressor is intentionally constrained; this is not a comparison with modern neural separators. Training-bin subsampling and the generator define the task.
- Absolute waveform SDR measures gain-sensitive fidelity, not groove, musicality or listener preference. No human listening results have been collected.
- The demo uses two preselected seeds (100 and 200), not representative cherry-picked winners. Metrics cover all 32 test clips. WAVs are PCM16 listening copies; evaluation uses unquantized float64 arrays.
- No confidence interval or population-level significance claim is made. Future work needs development-only tuning, independently varied stress factors, more seeds, consented listeners and permission-cleared real stems.

## Reproduce

```sh
python remix.py research
python -m pytest tests/
```

The research command regenerates its own outputs. The separate remix command never overwrites an existing path. JSON weights contain no pickle or executable objects. The standalone demo contains base64 WAVs and requires no network.
