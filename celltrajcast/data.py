"""Lazy readers for Shanghai HDF5 and ordered SEVIR VIL PNG windows."""

from pathlib import Path
import re

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import resize

from .protocols import HISTORY, LEADS, SIZE


def preprocess(raw):
    """Convert uint8 [T,H,W] to float32 [T,1,256,256] before splitting time."""
    if raw.dtype != np.uint8 or raw.ndim != 3 or min(raw.shape) < 1:
        raise ValueError("Radar must be a nonempty uint8 [T,H,W] array")
    tensor = torch.from_numpy(raw.copy()).unsqueeze(1).float().div_(255)
    return resize(tensor, [SIZE, SIZE], antialias=True)


def _read_vil(path):
    with Image.open(path) as image:
        if image.mode == "P":
            image = image.convert("RGBA")
        pixels = np.asarray(image)
    if pixels.ndim == 3:
        if pixels.shape[2] in (2, 4):
            if not np.all(pixels[..., -1] == 255):
                raise ValueError(f"Masked radar frame: {path}")
            pixels = pixels[..., :-1]
        if not (pixels == pixels[..., :1]).all():
            raise ValueError(f"Expected grayscale VIL, found color channels: {path}")
        pixels = pixels[..., 0]
    if pixels.ndim != 2 or pixels.dtype.kind not in "iu" or pixels.min() < 0 or pixels.max() > 255:
        raise ValueError(f"Expected integer VIL in [0,255]: {path}")
    return pixels.astype(np.uint8)


def _order(path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def _windows(split_dir):
    for folder in sorted((p for p in split_dir.iterdir() if p.is_dir()), key=_order):
        indexed = {}
        for path in folder.glob("*.png"):
            match = re.fullmatch(r"img_(\d+)\.png", path.name, re.IGNORECASE)
            if match is None or int(match[1]) in indexed:
                raise ValueError(f"Invalid or duplicate frame number: {path}")
            indexed[int(match[1])] = path
        n = len(indexed)
        if n not in (HISTORY + LEADS, 49):
            raise ValueError(f"Expected 25 or 49 PNG files: {folder}")
        first = min(indexed)
        if first not in (0, 1) or max(indexed) != first + n - 1:
            raise ValueError(f"Noncontiguous frame numbers: {folder}")
        frames = tuple(indexed[k] for k in sorted(indexed))
        for start in range(0, n - HISTORY - LEADS + 1, 7):
            yield f"{folder.name}__s{start:03d}", frames[start : start + HISTORY + LEADS]


class RadarDataset(Dataset):
    """Read a single split. Use history_only=True to avoid reading target pixels."""

    def __init__(self, dataset, path, split="test", *, history_only=False):
        self.path = Path(path)
        self.split = split
        self.history_only = history_only
        if dataset == "shanghai" and split in ("train", "test"):
            with h5py.File(self.path, "r") as file:
                group = file[split]
                keys = sorted((key for key in group if key != "all_len"), key=int)
                if len(keys) != int(group["all_len"][()]):
                    raise ValueError(f"Sample count mismatch in {split}")
                self.records = [(key, None) for key in keys]
        elif dataset == "sevir" and split in ("train", "valid", "test"):
            self.records = list(_windows(self.path / split))
        else:
            raise ValueError(f"Unsupported dataset and split: {dataset}/{split}")
        if not self.records:
            raise ValueError(f"No samples in {split}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample_id, files = self.records[index]
        stop = HISTORY if self.history_only else HISTORY + LEADS
        if files is None:
            with h5py.File(self.path, "r") as source:
                seq = source[self.split][sample_id]
                if seq.ndim != 3 or seq.shape[0] != HISTORY + LEADS:
                    raise ValueError(f"Expected [25,H,W] for {sample_id}")
                raw = seq[:stop]
        else:
            raw = np.stack([_read_vil(path) for path in files[:stop]])
        frames = preprocess(raw)
        sample = {"sample_id": sample_id, "history": frames[:HISTORY]}
        if not self.history_only:
            sample["truth"] = frames[HISTORY:]
        return sample
