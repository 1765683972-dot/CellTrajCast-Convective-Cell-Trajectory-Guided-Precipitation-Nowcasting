"""End-to-end checks of the paired NPZ interface."""

import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image

from celltrajcast.__main__ import main


def command(*args):
    with patch.object(sys, "argv", ["celltrajcast", *map(str, args)]):
        main()


class CommandTests(unittest.TestCase):
    def test_export_and_evaluation(self):
        root = Path("outputs") / uuid4().hex
        images = root / "test/sample_1"
        images.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        for t in range(25):
            Image.new("L", (16, 16), t * 10).save(images / f"img_{t}.png")
        command("prepare", "sevir", root, root / "windows", "--limit", 1)
        folder = root / "fields"
        folder.mkdir()
        with np.load(root / "windows/000000.npz", allow_pickle=False) as row:
            self.assertEqual(row["history"].shape, (5, 256, 256))
            self.assertEqual(row["truth"].shape, (20, 256, 256))
            forecast = np.repeat(row["history"][-1:], 20, axis=0)
            masks = np.zeros_like(forecast, dtype=np.int32)
            np.savez(
                folder / "pair.npz",
                sample_id=row["sample_id"],
                truth=row["truth"],
                prediction=forecast,
                truth_ids=masks,
                prediction_ids=masks,
            )
        report = root / "scores.json"
        command("evaluate", "sevir", folder, report, "--expected", 1, "--objects")
        results = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(results["pixels"]["samples"], 1)
        self.assertIsNone(results["objects"]["mean"]["TQ"])
        with self.assertRaises(ValueError):
            command("evaluate", "sevir", folder, root / "incomplete.json", "--expected", 2)
        shutil.copyfile(folder / "pair.npz", folder / "duplicate.npz")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            command("evaluate", "sevir", folder, root / "duplicate.json")
        self.assertFalse((root / "duplicate.json").exists())
