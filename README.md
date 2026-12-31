# CellTrajCast

**Convective Cell Trajectory Guided Precipitation Nowcasting**

This repository provides the data preparation and evaluation tools for
CellTrajCast. It supports Shanghai and SEVIR radar sequences, pixel-level
verification, and trajectory and area scores from externally tracked fields.

**Release scope** · Model training, inference, weights, tracking software and
datasets are outside this initial release. The tools run on CPU.

## Quick start

Use Python 3.10 or newer with a compatible PyTorch and torchvision pair.
From the repository root, install the package and run the self-contained
tests. The tests generate temporary data and require no dataset downloads.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m celltrajcast --help
```

## Prepare radar sequences

| Dataset | Input | Frame interval | Evaluation scale | Pixel thresholds |
| --- | --- | --- | --- | --- |
| Shanghai | HDF5 | 6 min | 90 | 20, 30, 35, 40 |
| SEVIR | Grayscale VIL PNG | 5 min | 255 | 16, 74, 133, 160, 181, 219 |

Both readers divide the original 8-bit values by 255 and resize to 256 × 256
with antialiased bilinear interpolation. Evaluation scales apply only when
thresholding normalized fields. Shanghai thresholds are expressed in the
dataset scale without assuming a physical dBZ conversion.

**Shanghai.** Each HDF5 split (`train`, `test`) contains an `all_len` count
and integer sample keys. Each sample is a uint8 array of shape [25, H, W].

**SEVIR.** Supply pre-extracted VIL sequences in this layout. Each requested
split is read independently. The optional `valid` split is never substituted
with test data.

```text
SEVIR/
  train/sample_1/img_1.png
  train/sample_1/img_2.png
  ...
  test/sample_1/img_1.png
  ...
```

Frame numbers must be contiguous starting at 0 or 1. The reader orders them
numerically. A 25-frame sample gives one window. A 49-frame sample gives
four windows at zero-based offsets 0, 7, 14 and 21.

Export a small subset first. Each command creates a new output directory
with one NPZ file per window and a JSON manifest. Remove `--limit` for the
whole split. Add `--history-only` to read only observed pixels.

```bash
python -m celltrajcast prepare sevir data/SEVIR outputs/sevir --split test --limit 2
python -m celltrajcast prepare shanghai data/shanghai.h5 outputs/shanghai --split test --limit 2
```

For a lazy PyTorch dataset, use the following interface.

```python
from celltrajcast.data import RadarDataset

dataset = RadarDataset("sevir", "data/SEVIR", "test", history_only=True)
sample = dataset[0]
print(sample["sample_id"], sample["history"].shape)  # [5, 1, 256, 256]
```

## Evaluate forecasts

Use one NPZ file per sample in a dedicated directory. Archives must contain
a unique string `sample_id` and two aligned float arrays `truth` and
`prediction`, both [20, H, W] on the normalized scale. The channel
dimension is omitted in exported files. Arrays load with pickle disabled.

The example below uses the last observed field as a persistence forecast
to demonstrate the file format. It runs after the SEVIR preparation example.

```python
from pathlib import Path
import numpy as np

out = Path("outputs/persistence")
out.mkdir()
for file in sorted(Path("outputs/sevir").glob("*.npz")):
    with np.load(file, allow_pickle=False) as data:
        prediction = np.repeat(data["history"][-1:], 20, axis=0)
        np.savez(out / file.name, sample_id=data["sample_id"],
                 truth=data["truth"], prediction=prediction)
```

```bash
python -m celltrajcast evaluate sevir outputs/persistence outputs/scores.json --expected 2
```

The JSON report includes CSI-M, POD, FAR, HSS, ETS, SSIM, MAE, MSE,
per-threshold scores, lead curves, the last ten leads, and raw counts.
Set `--expected` to the intended number of windows to catch incomplete runs.
Existing reports are protected against overwrites.

For optional TQ and ARE scoring, add `--objects` and supply integer
`truth_ids` and `prediction_ids` of shape [20, H, W] in each archive.
These masks must come from independent tracking of the observed and
predicted fields under the same policy.

See the [verification protocol](docs/evaluation.md) for definitions, matching
rules, aggregation and treatment of undefined leads.
