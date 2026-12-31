"""Streaming pixel scores, pooled across examples independently at each lead."""

import numpy as np
from skimage.metrics import structural_similarity

from .protocols import LEADS, PROTOCOLS


def fields(truth, prediction):
    """Validate one pair of normalized [20,H,W] sequences and clip predictions."""
    y, x = (np.asarray(a) for a in (truth, prediction))
    if x.shape != y.shape or y.ndim != 3 or y.shape[0] != LEADS or not y.size:
        raise ValueError(f"Expected matching [20,H,W] fields, got {y.shape} and {x.shape}")
    if any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (y, x)):
        raise ValueError("Expected finite floating-point fields")
    if y.min() < 0 or y.max() > 1:
        raise ValueError("Truth must be normalized to [0,1]")
    return y.astype(np.float32), np.clip(x, 0, 1).astype(np.float32)


class PixelScores:
    """Accumulate one forecast at a time, without retaining images."""

    def __init__(self, dataset):
        self.protocol = PROTOCOLS[dataset]
        self.samples = 0
        self.shape = None
        self.counts = np.zeros((LEADS, len(self.protocol.thresholds), 4), dtype=np.int64)
        self.image_sums = np.zeros((LEADS, 3), dtype=np.float64)

    def update(self, truth, prediction):
        """Add one sample. SSIM uses a 7-by-7 window and unit data range."""
        y, x = fields(truth, prediction)
        if min(y.shape[1:]) < 7 or self.shape not in (None, y.shape):
            raise ValueError("All fields need the same shape and at least 7x7 pixels")
        self.shape = y.shape
        delta = x - y
        self.image_sums[:, 0] += np.abs(delta).sum(axis=(1, 2))
        self.image_sums[:, 1] += np.square(delta).sum(axis=(1, 2))
        self.image_sums[:, 2] += [structural_similarity(a, b, data_range=1.0) for a, b in zip(y, x)]
        obs, pred = y * self.protocol.scale, x * self.protocol.scale
        for i, threshold in enumerate(self.protocol.thresholds):
            # A two-bit code gives TN=0, FP=1, FN=2 and TP=3.
            codes = 2 * (obs >= threshold) + (pred >= threshold)
            self.counts[:, i] += np.stack([np.bincount(row.ravel(), minlength=4) for row in codes])
        self.samples += 1

    def report(self):
        """Return JSON-ready summary, lead curves and raw contingency counts."""
        if not self.samples:
            raise ValueError("No forecasts evaluated")
        tn, fp, fn, tp = self.counts.astype(np.float64).transpose(2, 0, 1)
        eps = 1e-7
        union = tp + fp + fn
        expected = (tp + fp) / (union + tn + eps) * (tp + fn)
        ets = (tp - expected) / (union - expected + eps)
        scores = {
            "csi": tp / (union + eps),
            "pod": tp / (tp + fn + eps),
            "far": fp / (tp + fp + eps),
            "hss": 2 * ets / (1 + ets + eps),
            "ets": ets,
        }
        # Keep the reference spatial sums alongside the per-pixel averages.
        pixels = self.shape[1] * self.shape[2]
        abs_sum, squared_sum, ssim = self.image_sums.T / (self.samples + eps)
        images = {
            "mae": abs_sum / pixels,
            "mse": squared_sum / pixels,
            "ssim": ssim,
            "spatial_sum_mae": abs_sum,
            "spatial_sum_mse": squared_sum,
        }

        def aggregate(start):
            return {
                "csi_m": float(scores["csi"][start:].mean()),
                **{k: float(v[start:].mean()) for k, v in scores.items() if k != "csi"},
                "by_threshold": {k: v[start:].mean(axis=0).tolist() for k, v in scores.items()},
                **{k: float(v[start:].mean()) for k, v in images.items()},
            }

        return {
            "samples": self.samples,
            "scale": self.protocol.scale,
            "thresholds": list(self.protocol.thresholds),
            "mean": aggregate(0),
            "leads_11_20": aggregate(10),
            "by_lead": {k: v.tolist() for k, v in {**scores, **images}.items()},
            "count_order": ["tn", "fp", "fn", "tp"],
            "counts": self.counts.tolist(),
        }
