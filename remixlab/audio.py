"""Original procedural loops and gain-preserving audio primitives.

No recorded samples are used. Randomness is local to each seed, so generating
one clip cannot change another clip or contaminate a split.
"""
from dataclasses import dataclass
from pathlib import Path
from math import gcd
from io import BytesIO
from scipy.io import wavfile
import numpy as np

from scipy import signal
from scipy.ndimage import median_filter

SAMPLE_RATE = 16000
N_FFT = 512
HOP = 128
MEDIAN_WIDTH = 17


def validate_audio(x):
    """Reject ambiguous or invalid waveforms before spectral processing."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < N_FFT:
        raise ValueError("audio must be mono with at least 512 samples at 16 kHz")
    if not np.isfinite(x).all():
        raise ValueError("audio contains NaN or infinity")
    return x


def stft(x):
    """Invertible, zero-padded 512-point periodic Hann STFT, hop 128."""
    x = validate_audio(x)
    return signal.stft(x, fs=SAMPLE_RATE, window="hann", nperseg=N_FFT,
                       noverlap=N_FFT - HOP, boundary="zeros", padded=True)[2]


def istft(z, length):
    """Invert our STFT and trim the explicitly padded right boundary."""
    return signal.istft(z, fs=SAMPLE_RATE, window="hann", nperseg=N_FFT,
                        noverlap=N_FFT - HOP, boundary=True)[1][:length]


def local_medians(magnitude, width=MEDIAN_WIDTH):
    """Time median favors pitched energy; frequency median favors transients."""
    return (median_filter(magnitude, size=(1, width), mode="reflect"),
            median_filter(magnitude, size=(width, 1), mode="reflect"))


def separate(x, method="median", model=None):
    """Estimate pitched material and derive drums by exact residual subtraction."""
    x = validate_audio(x)
    z = stft(x)
    if method == "median":
        h, d = local_medians(np.abs(z))
        power = h * h + d * d
        mask = np.divide(h * h, power, out=np.full_like(power, 0.5), where=power > 0)
    elif method == "learned":
        if model is None:
            raise ValueError("learned method needs a trained model")
        mask = model.predict_mask(z)
    else:
        raise ValueError("method must be median or learned")
    harmonic = istft(z * mask, len(x))
    return harmonic, x - harmonic


def read_wav(path):
    """Normalize PCM correctly, downmix channels, then polyphase-resample to 16k.

    SciPy left-aligns 24-bit PCM in int32, so dtype-range normalization also
    handles that format. Unsigned PCM is centered before channel averaging.
    """
    rate, raw = wavfile.read(path)
    if rate <= 0 or raw.ndim not in (1, 2) or raw.size == 0:
        raise ValueError("WAV must contain nonempty mono or multichannel audio")
    if raw.ndim == 2 and raw.shape[1] not in (1, 2):
        raise ValueError("only mono and stereo WAV files are supported")
    if np.issubdtype(raw.dtype, np.unsignedinteger):
        midpoint = float(2 ** (np.iinfo(raw.dtype).bits - 1))
        x = (raw.astype(np.float64) - midpoint) / midpoint
    elif np.issubdtype(raw.dtype, np.signedinteger):
        x = raw.astype(np.float64) / float(-np.iinfo(raw.dtype).min)
    elif np.issubdtype(raw.dtype, np.floating):
        x = raw.astype(np.float64)
    else:
        raise ValueError("unsupported WAV sample encoding")
    if not np.isfinite(x).all():
        raise ValueError("WAV contains NaN or infinity")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = gcd(int(rate), SAMPLE_RATE)
        x = signal.resample_poly(x, SAMPLE_RATE // divisor, int(rate) // divisor)
    return validate_audio(x)


def wav_bytes(x):
    """Encode peak-limited mono PCM16; one common attenuation preserves balance."""
    x = validate_audio(x)
    peak = max(1.0, float(np.max(np.abs(x))))
    pcm = np.rint(np.clip(x / peak, -1, 1) * 32767).astype(np.int16)
    buffer = BytesIO()
    wavfile.write(buffer, SAMPLE_RATE, pcm)
    return buffer.getvalue()


def write_wav(path, x):
    """Exclusive creation prevents accidental overwrites, including inputs."""
    data = wav_bytes(x)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def remix_signal(harmonic, drums, gain=0.25):
    """Apply a finite drum amplitude gain in the documented range 0–4."""
    if not np.isfinite(gain) or not 0 <= gain <= 4:
        raise ValueError("drum gain must be finite and between 0 and 4")
    harmonic, drums = validate_audio(harmonic), validate_audio(drums)
    if harmonic.shape != drums.shape:
        raise ValueError("stem lengths must match")
    return harmonic + gain * drums


@dataclass
class Loop:
    """A known additive mixture, its reference stems and generation metadata."""
    seed: int
    condition: str
    bpm: int
    harmonic: np.ndarray
    drums: np.ndarray
    sample_rate: int = SAMPLE_RATE

    @property
    def mixture(self):
        """Compute the mixture without independently scaling either stem."""
        return self.harmonic + self.drums


def synth_loop(seed, condition="held-out"):
    """Synthesize eight beats; stress couples plucked notes and ringing drums."""
    if condition not in {"train", "held-out", "stress"}:
        raise ValueError("unknown synthesis condition")
    rng = np.random.default_rng(seed)
    bpm = int(rng.integers(95, 141))
    beat = 60.0 / bpm
    n = round(8 * beat * SAMPLE_RATE)
    h, d = np.zeros(n), np.zeros(n)
    root = int(rng.choice([45, 48, 50, 52, 55, 57]))
    scale = np.array([0, 3, 5, 7, 10, 12])
    stress = condition == "stress"
    for i in range(16):
        start = round(i * beat / 2 * SAMPLE_RATE)
        length = min(n - start, round(beat * (0.9 if stress else 2.2) * SAMPLE_RATE))
        t = np.arange(length) / SAMPLE_RATE
        midi = root + int(rng.choice(scale))
        f = 440 * 2 ** ((midi - 69) / 12)
        env = (1 - np.exp(-t / 0.004)) * np.exp(-t / (0.065 if stress else 0.55))
        tone = sum(np.sin(2 * np.pi * f * k * t + rng.uniform(0, 2 * np.pi)) / k ** 1.5 for k in range(1, 6))
        h[start:start + length] += rng.uniform(0.15, 0.25) * env * tone
    for i in range(16):
        start = round(i * beat / 2 * SAMPLE_RATE)
        length = min(n - start, round(0.65 * SAMPLE_RATE))
        t = np.arange(length) / SAMPLE_RATE
        noise = rng.normal(size=length)
        hat = (noise - np.r_[0, noise[:-1]]) * np.exp(-t / 0.022) * 0.045
        hit = hat
        if i % 4 == 0:
            phase = 2 * np.pi * (48 * t + 75 * 0.025 * (1 - np.exp(-t / 0.025)))
            hit = hit + 0.38 * np.sin(phase) * np.exp(-t / 0.11)
        if i % 4 == 2:
            hit = hit + 0.14 * noise * np.exp(-t / 0.07)
        if stress:
            hit = hit + 0.20 * np.sin(2 * np.pi * rng.uniform(180, 650) * t) * np.exp(-t / 0.28)
        d[start:start + length] += hit * rng.uniform(0.75, 1.15)
    h *= rng.uniform(0.8, 1.2)
    d *= rng.uniform(0.8, 1.2)
    scale_factor = 0.85 / max(1.0, float(np.max(np.abs(h + d))))
    return Loop(int(seed), condition, bpm, h * scale_factor, d * scale_factor)
