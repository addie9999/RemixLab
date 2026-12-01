# RemixLab

Can a listener turn down a drum part without dulling the attack of the surrounding notes? RemixLab compares a traditional harmonic/percussive separator with a small supervised model, then lets the listener judge the difference.

## Listen in a minute

Open **demo.html** in a desktop browser after extracting the ZIP. No install, network access or API key is needed. Choose a loop and a separation method, press **Play remix**, then move the drum slider while it plays. At 100% the two components reconstruct the input; at 0% you hear what the separator classified as pitched material.

In the blind test, the target is an exact remix made from the known original stems. Listen to the target, A and B. Pick the closer version, or record no preference. The page reveals which method produced each version after the vote. Shuffle to randomize the order again. Export responses before closing the page. Votes stay in the browser session.

## Research question and method

**Task.** Given a mono mixture of pitched notes and drums, estimate a time-frequency mask that allows the drum gain to be changed independently. The creator-facing experiment reduces drum amplitude to 25% (about -12 dB). The reference is the original pitched stem plus one-quarter of the original drum stem.

**Data.** The script generates eight-beat loops at 16 kHz with varying tempo, key, note choice, phase, hit intensity and mix balance. All audio is synthesized in this project. Ground-truth stems are available by construction. Training uses 32 distinct seeds (0-31). Testing uses 16 unseen seeds (100-115). A second set of 16 unseen seeds (200-215) introduces faster-decaying pitched notes and a ringing percussion tone. This makes the two sources' time-frequency patterns more alike. All sets share a generator; these results establish performance only in this controlled setting.

**Baseline.** A 512-sample Hann STFT with a 128-sample hop represents the mixture. A 17-frame time median emphasizes sustained energy; a 17-bin frequency median emphasizes broadband transients. Their squared magnitudes form a soft harmonic mask. This SciPy implementation follows the median-filter HPSS approach. [Reference and prior work](https://librosa.org/doc/0.11.0/generated/librosa.decompose.hpss.html)

**Learned method.** A ridge regressor predicts the clipped log ratio of true harmonic to drum power. Its five features describe local energy ratios at two scales and frequency. The model sees up to 5,000 active time-frequency bins per training loop. A sigmoid converts predictions into a soft mask. Source phase comes from the mixture. The drum estimate is the mixture minus the estimated pitched stem.

## Results

All values are clip-level means in decibels; higher is better. Absolute SDR uses the reference waveform and preserves gain error. Remix gain is the improvement in target SDR over leaving the original mix untouched.

| Evaluation set | Method | Pitched-stem SDR | Drum-stem SDR | Remix gain |
|---|---|---:|---:|---:|
| Held-out, 16 loops | Median filter | 5.00 | 3.31 | +3.31 |
| Held-out, 16 loops | Learned mask | 3.15 | 1.46 | +1.46 |
| Stress, 16 loops | Median filter | -4.47 | 2.79 | +2.79 |
| Stress, 16 loops | Learned mask | -6.34 | 0.93 | +0.93 |

The median filter gave the closer target remix on **32 of 32** test loops, so it is the default in the mix desk and CLI. Both methods improved the average target remix in both conditions. Both had negative average pitched-stem SDR on the stress set: isolating plucked notes from ringing drums remains a weakness. This experiment changes both sounds together, so it cannot attribute the drop to either one alone.

**Why two columns match.** With mixture-consistent estimates, remix error is the drum estimation error multiplied by the gain change. Against an untouched-mixture comparator, the common gain factor cancels. Drum SDR and remix gain therefore agree by construction and represent one piece of evidence.

**Musicality.** Waveform SDR measures fidelity to the target waveform. It does not measure artistic preference. The listening test is ready to collect responses; this report includes no human preference results. For a follow-up, recruit consenting listeners, use more excerpts, counterbalance the listening order and report votes by listener and clip. Ask specifically whether drum bleed, softened attacks or changes to the groove influenced each choice.

## Reproduce or remix your own audio

Tested with Python 3.13. In a virtual environment, run:

```sh
python -m pip install -r requirements.txt
python remix.py research
python remix.py remix audio/held-out/original.wav my-remix.wav --drums 0.25 --method median
```

The research command rebuilds the trained weights, 64 per-method result rows, example WAVs and standalone demo. The remix command accepts a PCM or floating-point WAV, downmixes stereo to mono, resamples to 16 kHz and exports 16-bit PCM. Output peaks above full scale are attenuated to prevent clipping. Choose a new output filename on each run. Use `--method learned` to compare the trained model. This prototype is intended for short excerpts.

## Audio permissions and next experiment

No artist recordings, external samples or pretrained audio models were used. The demo contains only original procedurally synthesized loops, and the local CLI does not upload audio. For an evaluation on real music, use recordings and isolated stems with permission for the proposed processing and separate permission for public demo redistribution. Record the contributor, permitted uses and attribution for each excerpt before including it. Reserve entire tracks and performers for testing to reduce train/test overlap.

For the next model iteration, vary the note envelope and percussion decay independently on a development set. Test whether a small temporal convolutional mask learns attack and decay cues the current regressor misses. Freeze the model before evaluating it on fresh seeds and permission-cleared recordings.
