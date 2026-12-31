"""Trajectory and strong-echo area metrics from independently tracked fields."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import fields
from .protocols import LEADS, PROTOCOLS


def _regions(labels, values, thresholds):
    """Remove regions smaller than six pixels at the current lead."""
    ids, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    keep = (ids > 0) & (counts >= 6)
    lookup = np.zeros(len(ids), dtype=np.int64)
    lookup[keep] = np.arange(1, keep.sum() + 1)
    dense = lookup[inverse.reshape(labels.shape)]
    areas = np.column_stack(
        [np.bincount(dense[values >= t], minlength=keep.sum() + 1)[1:] for t in thresholds]
    )
    return ids[keep], counts[keep], dense, areas


def _frame_pairs(iou):
    """Maximize cardinality first, then summed IoU among valid assignments."""
    reward = np.where(iou >= 0.1, min(iou.shape) + 1 + iou, 0.0)
    rows, cols = linear_sum_assignment(-reward)
    valid = reward[rows, cols] > 0
    return rows[valid], cols[valid]


class ObjectScores:
    """Pool counts per lead across samples. Each ID is local to one sequence."""

    def __init__(self, dataset):
        self.protocol = PROTOCOLS[dataset]
        self.samples = 0
        self.tubes = np.zeros((LEADS, 4), dtype=np.float64)
        self.area = np.zeros((LEADS, len(self.protocol.area_thresholds), 4), dtype=np.int64)

    def update(self, truth, prediction, truth_ids, prediction_ids):
        """Track masks use zero for background and persistent positive IDs."""
        y, x = fields(truth, prediction)
        g, p = np.asarray(truth_ids), np.asarray(prediction_ids)
        for mask in (g, p):
            if mask.shape != y.shape or mask.dtype.kind not in "iu" or mask.min() < 0:
                raise ValueError("Expected nonnegative integer [20,H,W] track masks")
        thresholds = self.protocol.area_thresholds
        observed, predicted, common = Counter(), Counter(), Counter()
        for t in range(LEADS):
            gi, ga, gm, gs = _regions(g[t], y[t] * self.protocol.scale, thresholds)
            pi, pa, pm, ps = _regions(p[t], x[t] * self.protocol.scale, thresholds)
            observed.update(dict(zip(gi, ga)))
            predicted.update(dict(zip(pi, pa)))
            width = len(pi) + 1
            joint = np.bincount((gm * width + pm).ravel(), minlength=(len(gi) + 1) * width)
            overlap = joint.reshape(-1, width)[1:, 1:]
            for i, j in zip(*overlap.nonzero()):
                common[gi[i], pi[j]] += overlap[i, j]

            # With disjoint masks a strict majority can match at most one tube.
            hits = 0
            quality = 0.0
            for (a, b), intersection in common.items():
                union = observed[a] + predicted[b] - intersection
                if intersection * 2 > union:
                    hits += 1
                    quality += intersection / union
            self.tubes[t] += (quality, hits, len(predicted) - hits, len(observed) - hits)

            # Area uses a fresh 2-D assignment at each lead, independent of TQ.
            rows, cols = _frame_pairs(overlap / (ga[:, None] + pa - overlap))
            self.area[t, :, 0] += np.abs(gs[rows] - ps[cols]).sum(axis=0)
            self.area[t, :, 1] += gs.sum(axis=0) - gs[rows].sum(axis=0)
            self.area[t, :, 2] += ps.sum(axis=0) - ps[cols].sum(axis=0)
            self.area[t, :, 3] += gs.sum(axis=0)
        self.samples += 1

    def report(self):
        """Return dimensionless ratios. Undefined leads are excluded from means."""
        if not self.samples:
            raise ValueError("No tracked samples evaluated")

        def ratios(num, den):
            return [float(n / d) if d else None for n, d in zip(num, den)]

        def average(values):
            valid = [v for v in values if v is not None]
            return float(np.mean(valid)) if valid else None

        quality, tp, fp, fn = self.tubes.T
        curves = {"TQ": ratios(quality, tp + (fp + fn) / 2)}
        for i, threshold in enumerate(self.protocol.area_thresholds):
            terms = self.area[:, i]
            curves[f"ARE{threshold}"] = ratios(terms[:, :3].sum(axis=1), terms[:, 3])
        return {
            "samples": self.samples,
            "by_lead": curves,
            "mean": {k: average(v) for k, v in curves.items()},
            "leads_11_20": {k: average(v[10:]) for k, v in curves.items()},
            "tube_order": ["summed_iou", "tp", "fp", "fn"],
            "tube_counts": self.tubes.tolist(),
            "area_thresholds": list(self.protocol.area_thresholds),
            "area_order": ["matched_error", "missed_area", "false_area", "truth_area"],
            "area_counts": self.area.tolist(),
        }
