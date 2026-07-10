#!/usr/bin/env python3
"""Compute per-field exact-match recall of a predictions.csv against a ground-truth split.

Usage:
    python scripts/run_eval.py --split train
    python scripts/run_eval.py --split test --predictions outputs/test_predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import compute_recall, load_ground_truth
from src.llm import FIELDS

ROOT = Path(__file__).resolve().parent.parent


def load_predictions(csv_path: Path) -> dict[str, dict]:
    predictions: dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            predictions[row["File Name"]] = {field: row.get(field, "") for field in FIELDS}
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    gt_csv = ROOT / "data" / f"{args.split}.csv"
    pred_csv = Path(args.predictions) if args.predictions else ROOT / "outputs" / f"{args.split}_predictions.csv"
    out_path = Path(args.out) if args.out else ROOT / "outputs" / f"{args.split}_metrics.json"

    ground_truth = load_ground_truth(gt_csv)
    predictions = load_predictions(pred_csv)
    metrics = compute_recall(predictions, ground_truth)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nPer-field recall ({args.split}):")
    for field, recall in metrics["per_field_recall"].items():
        print(f"  {field:28s} {recall:.2f}")
    print(f"  {'OVERALL':28s} {metrics['overall_recall']:.2f}")
    print(f"\nFull detail written to {out_path}")


if __name__ == "__main__":
    main()
