"""Regression cases for pooling, threshold ties and track fragmentation."""

import unittest
import numpy as np

from celltrajcast.metrics import PixelScores
from celltrajcast.objects import ObjectScores


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.zero = np.zeros((20, 8, 8), dtype=np.float32)
        self.mask = np.ones_like(self.zero, dtype=np.int32)

    def test_threshold_and_pooling(self):
        meter = PixelScores("shanghai")
        y = self.zero + np.float32(40 / 90)
        meter.update(y, y)
        sparse = self.zero.copy()
        sparse[:, 0, 0] = 1
        meter.update(sparse, self.zero)
        result = meter.report()
        self.assertEqual(result["counts"][0][-1], [63, 0, 1, 64])
        self.assertAlmostEqual(result["mean"]["csi_m"], 64 / 65)
        self.assertAlmostEqual(result["mean"]["mae"], 1 / 128)

    def test_perfect_and_invalid(self):
        meter = PixelScores("sevir")
        meter.update(self.zero + 1, self.zero + 2)
        self.assertAlmostEqual(meter.report()["mean"]["ssim"], 1, places=6)
        with self.assertRaises(ValueError):
            meter.update(self.zero, self.zero + np.nan)
        with self.assertRaises(ValueError):
            meter.update(self.zero[:5], self.zero)

    def test_fragmented_trajectory(self):
        meter = ObjectScores("shanghai")
        ids = self.mask.copy()
        ids[10:] = 2
        meter.update(self.zero + 1, self.zero + 1, self.mask, ids)
        scores = meter.report()["by_lead"]
        self.assertEqual(scores["TQ"][9], 1.0)
        self.assertEqual(scores["TQ"][-1], 0.0)
        self.assertEqual(scores["ARE40"][-1], 0.0)

    def test_empty_and_unmatched(self):
        meter = ObjectScores("sevir")
        left = self.mask.copy()
        left[:, :, 2:] = 0
        meter.update(self.zero + 1, self.zero + 1, left, self.mask - left)
        self.assertEqual(meter.report()["mean"]["ARE219"], 4)
        self.assertEqual(meter.report()["mean"]["TQ"], 0)
        meter.update(self.zero + 1, self.zero + 1, self.mask, self.mask)
        self.assertAlmostEqual(meter.report()["mean"]["ARE219"], 64 / 80)
        empty = ObjectScores("shanghai")
        empty.update(self.zero, self.zero, left * 0, left * 0)
        self.assertIsNone(empty.report()["mean"]["TQ"])
        self.assertIsNone(empty.report()["mean"]["ARE40"])
