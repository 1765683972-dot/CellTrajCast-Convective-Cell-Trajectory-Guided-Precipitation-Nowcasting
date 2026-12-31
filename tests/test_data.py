"""Small generated fixtures. No radar data or network access required."""

from pathlib import Path
import shutil
import unittest
from uuid import uuid4

import h5py
import numpy as np
from PIL import Image
import torch

from celltrajcast.data import RadarDataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("outputs") / uuid4().hex
        self.root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.root)

    def png_sample(self, name, count):
        folder = self.root / "test" / name
        folder.mkdir(parents=True)
        for i in reversed(range(1, count + 1)):
            Image.new("L", (12, 12), i).save(folder / f"img_{i}.png")
        return folder

    def test_sevir_windows(self):
        self.png_sample("sample_10", 25)
        self.png_sample("sample_2", 49)
        dataset = RadarDataset("sevir", self.root)
        self.assertEqual(len(dataset), 5)
        self.assertEqual(dataset[3]["sample_id"], "sample_2__s021")
        self.assertEqual(dataset[4]["sample_id"], "sample_10__s000")
        torch.testing.assert_close(dataset[0]["truth"][:, 0, 0, 0], torch.arange(6, 26) / 255)
        self.assertEqual(dataset[3]["history"].shape, (5, 1, 256, 256))
        self.assertAlmostEqual(dataset[3]["history"][0, 0, 0, 0].item(), 22 / 255)

    def test_history_only_skips_future_pixels(self):
        folder = self.png_sample("sample_1", 25)
        Image.new("RGB", (12, 12), "red").save(folder / "img_6.png")
        self.assertNotIn("truth", RadarDataset("sevir", self.root, history_only=True)[0])
        with self.assertRaises(ValueError):
            RadarDataset("sevir", self.root)[0]
        (folder / "img_6.png").rename(folder / "img_26.png")
        with self.assertRaises(ValueError):
            RadarDataset("sevir", self.root)

    def test_shanghai(self):
        path = self.root / "shanghai.h5"
        with h5py.File(path, "w") as file:
            group = file.create_group("test")
            group["all_len"] = 2
            for key in ("10", "2"):
                group[key] = np.full((25, 16, 16), int(key), dtype=np.uint8)
        example = RadarDataset("shanghai", path)[0]
        self.assertEqual(example["sample_id"], "2")
        self.assertAlmostEqual(example["truth"][0, 0, 0, 0].item(), 2 / 255)
        with self.assertRaises(ValueError):
            RadarDataset("shanghai", path, "valid")
