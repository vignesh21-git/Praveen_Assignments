"""Per-field exact-match recall, as defined in the assignment brief."""
from __future__ import annotations

import csv
from pathlib import Path

from .llm import FIELDS

# Ground-truth CSVs use "Aggrement" (sic) as the column prefix.
CSV_COLUMN_FOR_FIELD = {
    "Agreement Value": "Aggrement Value",
    "Agreement Start Date": "Aggrement Start Date",
    "Agreement End Date": "Aggrement End Date",
    "Renewal Notice (Days)": "Renewal Notice (Days)",
    "Party One": "Party One",
    "Party Two": "Party Two",
}


def load_ground_truth(csv_path: str | Path) -> dict[str, dict]:
    ground_truth: dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ground_truth[row["File Name"]] = row
    return ground_truth


def _normalize(value: str) -> str:
    """Whitespace/casing hygiene only - not field extraction logic."""
    return " ".join(str(value).split()).strip().lower()


def compute_recall(predictions: dict[str, dict], ground_truth: dict[str, dict]) -> dict:
    """Per-field recall = matches / (matches + non-matches), over files present in ground_truth."""
    per_field_true = {f: 0 for f in FIELDS}
    per_field_total = {f: 0 for f in FIELDS}
    per_file_detail: dict[str, dict] = {}

    for stem, gt_row in ground_truth.items():
        pred_row = predictions.get(stem, {f: "" for f in FIELDS})
        per_file_detail[stem] = {}
        for field in FIELDS:
            gt_value = gt_row.get(CSV_COLUMN_FOR_FIELD[field], "")
            pred_value = pred_row.get(field, "")
            matched = _normalize(gt_value) == _normalize(pred_value)
            per_field_total[field] += 1
            if matched:
                per_field_true[field] += 1
            per_file_detail[stem][field] = {
                "ground_truth": gt_value,
                "predicted": pred_value,
                "matched": matched,
            }

    per_field_recall = {
        field: (per_field_true[field] / per_field_total[field]) if per_field_total[field] else 0.0
        for field in FIELDS
    }
    overall_recall = (
        sum(per_field_true.values()) / sum(per_field_total.values())
        if sum(per_field_total.values())
        else 0.0
    )

    return {
        "per_field_recall": per_field_recall,
        "overall_recall": overall_recall,
        "per_file_detail": per_file_detail,
    }
