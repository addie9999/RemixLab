"""Audio invariants for original synthesis and mixture-consistent separation."""
import importlib.util
import numpy as np
import pytest


def test_median_stft_roundtrip_is_mixture_consistent():
    from remixlab import audio
    assert hasattr(audio, "separate"), "median separator not implemented"
    x = audio.synth_loop(100).mixture
    z = audio.stft(x)
    assert z.shape[0] == 257
    np.testing.assert_allclose(audio.istft(z, len(x)), x, atol=1e-12)
    harmonic, drums = audio.separate(x)
    assert harmonic.shape == drums.shape == x.shape
    np.testing.assert_allclose(harmonic + drums, x, atol=1e-14)
    assert np.isfinite(harmonic).all()
    h0, d0 = audio.separate(np.zeros(512))
    np.testing.assert_array_equal(h0, 0)
    np.testing.assert_array_equal(d0, 0)
    with pytest.raises(ValueError):
        audio.separate(np.zeros(511))
    with pytest.raises(ValueError):
        audio.separate(np.full(512, np.nan))
    with pytest.raises(ValueError):
        audio.separate(np.zeros(512), method="other")


def test_wav_io_resamples_integer_float_stereo_and_refuses_overwrite(tmp_path):
    from remixlab import audio
    from scipy.io import wavfile
    assert hasattr(audio, "read_wav"), "WAV I/O not implemented"
    for dtype in (np.uint8, np.int16, np.int32, np.float32, np.float64):
        t = np.arange(4410) / 44100
        mono = 0.2 * np.sin(2 * np.pi * 440 * t)
        stereo = np.stack([mono, mono], axis=1)
        if dtype == np.uint8:
            source = np.rint(stereo * 128 + 128).astype(dtype)
        elif np.issubdtype(dtype, np.signedinteger):
            source = np.rint(stereo * (-np.iinfo(dtype).min)).astype(dtype)
        else:
            source = stereo.astype(dtype)
        path = tmp_path / (np.dtype(dtype).name + ".wav")
        wavfile.write(path, 44100, source)
        x = audio.read_wav(path)
        assert x.shape == (1600,)
        assert 0.18 < np.max(np.abs(x)) < 0.22
        with pytest.raises(FileExistsError):
            audio.write_wav(path, x)
    out = tmp_path / "limited.wav"
    audio.write_wav(out, np.linspace(-2, 2, 1600))
    rate, data = wavfile.read(out)
    assert rate == 16000 and data.dtype == np.int16
    assert np.max(np.abs(data.astype(float))) <= 32767
    for invalid in (np.array([], dtype=float), np.zeros(20), np.full(512, np.nan)):
        bad = tmp_path / "bad.wav"
        wavfile.write(bad, 16000, invalid)
        with pytest.raises(ValueError):
            audio.read_wav(bad)
    for gain in (-1, float("nan"), float("inf"), 4.01):
        with pytest.raises(ValueError):
            audio.remix_signal(np.zeros(512), np.zeros(512), gain)
    np.testing.assert_allclose(audio.remix_signal(np.ones(512), np.ones(512), 0.25), 1.25)


def test_read_wav_24bit_pcm_left_aligned(tmp_path):
    import struct
    from remixlab import audio

    values = [-8388608, -4194304, 0, 4194304, 8388607]
    samples = values * 103
    pcm = b"".join((value & 0xFFFFFF).to_bytes(3, "little") for value in samples)
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 48000, 3, 24)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(pcm)) + pcm
    wav = b"RIFF" + struct.pack("<I", len(body)) + body
    path = tmp_path / "24bit.wav"
    path.write_bytes(wav)

    decoded = audio.read_wav(path)
    expected = np.array(values * 103, dtype=np.float64) / 8388608
    assert decoded.shape == (len(samples),)
    np.testing.assert_allclose(decoded, expected, atol=1 / 8388608)


def test_cli_exports_both_methods_and_reports_invalid_inputs(tmp_path):
    from pathlib import Path
    import subprocess
    import sys
    from scipy.io import wavfile
    from remixlab.model import train_model
    script = Path(__file__).resolve().parents[1] / "remix.py"
    assert script.is_file(), "CLI not implemented"
    source = tmp_path / "source.wav"
    wavfile.write(source, 16000, np.zeros(1600, dtype=np.int16))
    weights = tmp_path / "weights.json"
    train_model([0], 100).save(weights)
    for method in ("median", "learned"):
        output = tmp_path / (method + ".wav")
        command = [sys.executable, str(script), "remix", str(source), str(output), "--method", method, "--model", str(weights)]
        done = subprocess.run(command, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert output.is_file()
        repeated = subprocess.run(command, capture_output=True, text=True)
        assert repeated.returncode != 0 and "exists" in repeated.stderr.lower()
    same = subprocess.run([sys.executable, str(script), "remix", str(source), str(source)], capture_output=True, text=True)
    assert same.returncode != 0
    for gain in ("nan", "inf", "-1", "5"):
        bad = subprocess.run([sys.executable, str(script), "remix", str(source), str(tmp_path / "bad-out.wav"), "--drums", gain], capture_output=True, text=True)
        assert bad.returncode != 0 and not (tmp_path / "bad-out.wav").exists()
    for data in (np.zeros(0, np.float32), np.zeros(20, np.int16), np.full(600, np.nan)):
        bad_path = tmp_path / "bad-source.wav"
        wavfile.write(bad_path, 16000, data)
        bad = subprocess.run([sys.executable, str(script), "remix", str(bad_path), str(tmp_path / "bad-out.wav")], capture_output=True, text=True)
        assert bad.returncode != 0 and "Traceback" not in bad.stderr


def test_deterministic_eight_beat_synthesis_has_true_stems():
    assert importlib.util.find_spec("remixlab") is not None, "synthesis package not implemented"
    from remixlab.audio import synth_loop
    a = synth_loop(100, "held-out")
    b = synth_loop(100, "held-out")
    assert a.sample_rate == 16000
    assert len(a.mixture) == round(8 * 60 / a.bpm * 16000)
    np.testing.assert_array_equal(a.mixture, b.mixture)
    np.testing.assert_allclose(a.mixture, a.harmonic + a.drums, atol=1e-14)
    assert np.max(np.abs(a.mixture)) < 1
    assert np.mean(a.harmonic ** 2) > 0
    assert np.mean(a.drums ** 2) > 0
    assert not np.array_equal(a.mixture, synth_loop(101, "held-out").mixture)
    stress = synth_loop(200, "stress")
    assert np.isfinite(stress.mixture).all()
