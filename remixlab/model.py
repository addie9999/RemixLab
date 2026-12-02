"""Small supervised log-power mask with train-only feature normalization.

Weights are numbers in JSON, never executable pickle. The model is deliberately
small: five local spectral descriptors and one fixed ridge penalty.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .audio import synth_loop, stft, local_medians

FEATURE_NAMES = ("log_h17_d17", "log_h5_d5", "log_h17_mixture", "log_d17_mixture", "frequency_fraction")
EPS = 1e-12
TARGET_CLIP = 8.0
RIDGE_ALPHA = 10.0


def features(z):
    """Describe bins at median widths 17 and 5, without reference stem access."""
    magnitude = np.abs(z)
    h17, d17 = local_medians(magnitude, 17)
    h5, d5 = local_medians(magnitude, 5)
    ratio = lambda a, b: np.clip(np.log((a + EPS) / (b + EPS)), -12, 12)
    frequency = np.broadcast_to(np.linspace(0, 1, z.shape[0])[:, None], z.shape)
    return np.stack([ratio(h17, d17), ratio(h5, d5), ratio(h17, magnitude),
                     ratio(d17, magnitude), frequency], axis=-1)


@dataclass
class MaskModel:
    """Portable standardized linear predictor of clipped log power ratio."""
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    metadata: dict
    feature_names = FEATURE_NAMES

    def predict_mask(self, z):
        """A sigmoid turns predicted log(H power / D power) into a soft mask."""
        f = features(z)
        logits = ((f - self.mean) / self.scale) @ self.coefficients + self.intercept
        return expit(np.clip(logits, -TARGET_CLIP, TARGET_CLIP))

    def save(self, path):
        """Write a fully numeric, inspectable inference artifact."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "feature_names": list(FEATURE_NAMES),
                   "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                   "coefficients": self.coefficients.tolist(), "intercept": self.intercept,
                   "metadata": self.metadata}
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Validate dimensions, feature schema and finite numeric weights."""
        try:
            p = json.loads(Path(path).read_text(encoding="utf-8"))
            if p["schema_version"] != 1 or p["feature_names"] != list(FEATURE_NAMES):
                raise ValueError("unsupported model schema")
            arrays = [np.asarray(p[k], dtype=float) for k in ("mean", "scale", "coefficients")]
            intercept = float(p["intercept"])
            if any(a.shape != (5,) or not np.isfinite(a).all() for a in arrays):
                raise ValueError("invalid model dimensions or numbers")
            if np.any(arrays[1] <= 0) or not np.isfinite(intercept):
                raise ValueError("invalid model normalization")
            return cls(*arrays, intercept, p["metadata"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid model JSON") from exc


def train_model(seeds=range(32), max_bins=5000):
    """Fit only seeds 0–31; the scaler sees the same sampled training bins.

    Active means mixture-bin power is above 1e-6 of that clip's peak power.
    Sampling is without replacement with a fixed, clip-local random generator.
    """
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in range(32) for s in seeds):
        raise ValueError("training seeds must be unique integers from 0 through 31")
    if not isinstance(max_bins, int) or not 1 <= max_bins <= 5000:
        raise ValueError("max_bins must be an integer from 1 through 5000")
    xs, ys, counts = [], [], []
    for seed in seeds:
        loop = synth_loop(seed, "train")
        z, zh, zd = stft(loop.mixture), stft(loop.harmonic), stft(loop.drums)
        power = np.abs(z) ** 2
        active = np.flatnonzero(power.ravel() > power.max() * 1e-6)
        selected = np.random.default_rng(seed + 1729).choice(active, min(max_bins, len(active)), replace=False)
        xs.append(features(z).reshape(-1, 5)[selected])
        targets = np.clip(np.log((np.abs(zh) ** 2 + EPS) / (np.abs(zd) ** 2 + EPS)), -TARGET_CLIP, TARGET_CLIP)
        ys.append(targets.ravel()[selected])
        counts.append(len(selected))
    x, y = np.concatenate(xs), np.concatenate(ys)
    scaler = StandardScaler().fit(x)
    ridge = Ridge(alpha=RIDGE_ALPHA, solver="cholesky").fit(scaler.transform(x), y)
    metadata = {"training_seeds": seeds, "sampled_bins": int(len(y)), "bins_per_clip": counts,
                "max_bins_per_clip": max_bins, "active_power_fraction": 1e-6,
                "sampling_seed_offset": 1729, "ridge_alpha": RIDGE_ALPHA,
                "target_log_power_clip": [-TARGET_CLIP, TARGET_CLIP],
                "feature_names": list(FEATURE_NAMES), "scaler_fit_split": "training only"}
    return MaskModel(scaler.mean_, scaler.scale_, ridge.coef_, float(ridge.intercept_), metadata)
