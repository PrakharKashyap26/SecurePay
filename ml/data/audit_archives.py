"""Audit zip metadata and CSV contents without extracting or unpickling.

Example: python -m ml.data.audit_archives simulated-data-raw-main.zip archive.zip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def audit_csv(zf: zipfile.ZipFile, member: str) -> dict:
    with zf.open(member) as binary:
        reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
        fields = reader.fieldnames or []
        missing = Counter()
        class_counts = Counter()
        exact_rows: set[tuple[str, ...]] = set()
        duplicate_rows = 0
        rows = 0
        for row in reader:
            rows += 1
            vals = tuple(row.get(c) or "" for c in fields)
            for c, value in zip(fields, vals):
                if not value.strip():
                    missing[c] += 1
            if vals in exact_rows:
                duplicate_rows += 1
            else:
                exact_rows.add(vals)
            for label_col in ("fraud", "isFraud", "label", "class"):
                if label_col in row:
                    class_counts[row[label_col]] += 1
                    break
    total = sum(class_counts.values())
    positive = sum(v for k, v in class_counts.items() if k.strip().lower() in {"1", "true", "fraud"})
    return {
        "member": member,
        "rows": rows,
        "columns": fields,
        "missing_count_by_column": dict(missing),
        "exact_duplicate_rows": duplicate_rows,
        "class_counts": dict(class_counts),
        "positive_class_prevalence": positive / total if total else None,
    }


def audit_archive(path: Path) -> dict:
    result = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
    with zipfile.ZipFile(path) as zf:
        result["zip_integrity_error_member"] = zf.testzip()
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        csvs = [n for n in names if n.lower().endswith(".csv")]
        pickles = [n for n in names if n.lower().endswith((".pkl", ".pickle"))]
        result["member_count"] = len(names)
        result["csv_files"] = [audit_csv(zf, name) for name in csvs]
        result["pickle_members"] = {
            "count": len(pickles),
            "first": pickles[0] if pickles else None,
            "last": pickles[-1] if pickles else None,
            "row_count_missingness_duplicates_prevalence": "not inspected: pickle members are untrusted and were not deserialized",
        }
        banksim_names = {Path(n).name for n in names}
        result["dataset_identification"] = (
            "BankSim transaction and network export (confirmed by bs140513_032310.csv and bsNET140513_032310.csv)"
            if {"bs140513_032310.csv", "bsNET140513_032310.csv"}.issubset(banksim_names)
            else "Not identified from member names"
        )
    return result


def audit_csv_path(path: Path) -> dict:
    """Audit a root CSV incrementally; never deserialize object/pickle files."""
    result = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = Counter(); class_counts = Counter(); exact_rows: set[tuple[str, ...]] = set()
        duplicates = 0; rows = 0
        for row in reader:
            rows += 1
            values = tuple(row.get(c) or "" for c in fields)
            for column, value in zip(fields, values):
                if not value.strip(): missing[column] += 1
            if values in exact_rows: duplicates += 1
            else: exact_rows.add(values)
            if "label" in row: class_counts[row["label"]] += 1
    result.update({"rows": rows, "columns": fields, "missing_count_by_column": dict(missing),
                   "exact_duplicate_rows": duplicates, "class_counts": dict(class_counts)})
    if path.name.casefold().startswith("phiusiil"):
        result["label_semantics"] = "raw PhiUSIIL label: 1=legitimate, 0=phishing; model target inverts this"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/dataset_audit.json"))
    args = parser.parse_args()
    report = {"archives": [audit_archive(p) for p in args.archives if p.suffix.casefold() != ".csv"],
              "datasets": [audit_csv_path(p) for p in args.archives if p.suffix.casefold() == ".csv"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved audit metadata to {args.output}")


if __name__ == "__main__":
    main()
