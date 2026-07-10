#!/usr/bin/env python3
"""Run the extraction pipeline over data/<split>/ and save predictions.csv.

Usage:
    python scripts/run_predictions.py --split train --model mistral
    python scripts/run_predictions.py --split test  --model mistral
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm import FIELDS
from src.pipeline import run_on_folder

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--model", default="mistral")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    folder = ROOT / "data" / args.split
    out_path = Path(args.out) if args.out else ROOT / "outputs" / f"{args.split}_predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running extraction on {folder} with model={args.model} ...", file=sys.stderr)
    results = run_on_folder(folder, model=args.model)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["File Name", *FIELDS])
        for stem in sorted(results):
            row = results[stem]
            writer.writerow([stem, *[row.get(field, "") for field in FIELDS]])

    print(f"Wrote {len(results)} predictions to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
