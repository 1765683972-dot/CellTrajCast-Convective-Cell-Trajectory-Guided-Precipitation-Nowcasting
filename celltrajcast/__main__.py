"""Command-line data preparation and evaluation for CellTrajCast."""

import argparse
import json
from pathlib import Path

import numpy as np

from .protocols import PROTOCOLS


def prepare(args):
    """Export numbered windows and a manifest into a new directory."""
    from .data import RadarDataset

    data = RadarDataset(args.dataset, args.source, args.split, history_only=args.history_only)
    count = len(data) if args.limit is None else min(args.limit, len(data))
    args.output.mkdir(parents=True, exist_ok=False)
    for index in range(count):
        sample = data[index]
        arrays = {k: value[:, 0].numpy() for k, value in sample.items() if k != "sample_id"}
        np.savez_compressed(
            args.output / f"{index:06d}.npz", sample_id=sample["sample_id"], **arrays
        )
    manifest = dict(
        dataset=args.dataset,
        split=args.split,
        history_only=args.history_only,
        available=len(data),
        exported=count,
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {count} of {len(data)} windows to {args.output}")


def evaluate(args):
    """Evaluate a folder of paired forecasts without loading them all in RAM."""
    from .metrics import PixelScores
    from .objects import ObjectScores

    pixels = PixelScores(args.dataset)
    objects = ObjectScores(args.dataset) if args.objects else None
    seen = set()
    files = sorted(args.source.glob("*.npz"))
    if not files or (args.expected is not None and len(files) != args.expected):
        raise ValueError(f"Found {len(files)} files, expected {args.expected or 'at least one'}")
    for path in files:
        with np.load(path, allow_pickle=False) as item:
            required = {"sample_id", "truth", "prediction"}
            if objects:
                required.update(("truth_ids", "prediction_ids"))
            missing = required.difference(item.files)
            if missing:
                raise ValueError(f"{path}: missing {sorted(missing)}")
            key = item["sample_id"].item()
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError(f"{path}: invalid or duplicate sample_id")
            seen.add(key)
            truth, prediction = item["truth"], item["prediction"]
            pixels.update(truth, prediction)
            if objects:
                objects.update(truth, prediction, item["truth_ids"], item["prediction_ids"])
    report = {"dataset": args.dataset, "pixels": pixels.report()}
    if objects:
        report["objects"] = objects.report()
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"Evaluated {len(seen)} samples. CSI-M = {report['pixels']['mean']['csi_m']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    for name, function in (("prepare", prepare), ("evaluate", evaluate)):
        command = actions.add_parser(name, help=function.__doc__)
        command.set_defaults(run=function)
        command.add_argument("dataset", choices=PROTOCOLS)
        command.add_argument("source", type=Path)
        command.add_argument("output", type=Path)
        if name == "prepare":
            command.add_argument("--split", default="test", choices=["train", "valid", "test"])
            command.add_argument("--history-only", action="store_true")
            command.add_argument("--limit", type=int, help="Maximum number of windows to export")
        else:
            command.add_argument("--expected", type=int, help="Require exactly this many samples")
            command.add_argument(
                "--objects", action="store_true", help="Require track masks and score them"
            )
    args = parser.parse_args()
    for key in ("limit", "expected"):
        value = getattr(args, key, None)
        if value is not None and value < 1:
            parser.error(f"--{key} must be positive")
    args.run(args)


if __name__ == "__main__":
    main()
