"""Schema-mapping adapters for multi-dataset SecurePay ingestion.

Supports:
- `ieee_cis`: Kaggle IEEE-CIS `train_transaction.csv` + `train_identity.csv`
- `canonical_csv`: Any CSV/Parquet mapped via `column_map` in `ml/datasets/manifest.yaml`
- `paysim`: PaySim synthetic mobile-money CSV (`step`, `type`, `amount`, `nameOrig`, `nameDest`, `isFraud`)
- Generic fallback auto-discovery for any extra CSV/Parquet dropped under `data/sources/<name>/`
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ml.pipelines.data import load_ieee_cis_normalized

CANONICAL_COLUMNS = [
    "transaction_id",
    "user_id",
    "recipient_id",
    "timestamp_sec",
    "amount",
    "label",
    "product_cd",
    "card_network",
    "card_type",
    "addr1_missing",
    "device_type",
    "device_id",
    "domain",
    "currency",
]


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def _load_canonical(spec: Mapping[str, Any]) -> pd.DataFrame:
    path = Path(spec["path"])
    if path.is_dir():
        files = sorted(list(path.glob("*.csv")) + list(path.glob("*.parquet")))
        if not files:
            raise FileNotFoundError(f"No CSV/Parquet files in {path}")
        df = _read_table(files[0])
    else:
        df = _read_table(path)

    cmap = spec.get("column_map") or {}
    rename = {src: dst for dst, src in cmap.items() if src in df.columns}
    if rename:
        df = df.rename(columns=rename)

    required = {"transaction_id", "user_id", "timestamp_sec", "amount", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset '{spec['id']}' missing required canonical columns: {sorted(missing)}")

    out = pd.DataFrame({
        "transaction_id": df["transaction_id"].astype(str),
        "user_id": df["user_id"].astype(str),
        "recipient_id": df["recipient_id"].fillna("__MISSING__").astype(str) if "recipient_id" in df.columns else "__MISSING__",
        "timestamp_sec": df["timestamp_sec"].astype("float64"),
        "amount": df["amount"].astype("float64"),
        "label": df["label"].astype("int8"),
        "product_cd": df["product_cd"].fillna("__MISSING__").astype(str) if "product_cd" in df.columns else "W",
        "card_network": df["card_network"].fillna("__MISSING__").astype(str) if "card_network" in df.columns else "__MISSING__",
        "card_type": df["card_type"].fillna("__MISSING__").astype(str) if "card_type" in df.columns else "__MISSING__",
        "addr1_missing": df["addr1_missing"].fillna(False).astype(bool) if "addr1_missing" in df.columns else False,
        "device_type": df["device_type"].fillna("__MISSING__").astype(str) if "device_type" in df.columns else "__MISSING__",
        "device_id": df["device_id"].fillna("__MISSING__").astype(str) if "device_id" in df.columns else "__MISSING__",
        "domain": str(spec.get("domain", spec["id"])),
        "currency": str(spec.get("currency", "UNKNOWN")),
    })
    return out.sort_values(["timestamp_sec", "transaction_id"], kind="mergesort").reset_index(drop=True)


def _load_paysim(spec: Mapping[str, Any]) -> pd.DataFrame:
    path = Path(spec["path"])
    if path.is_dir():
        files = sorted(list(path.glob("*.csv")) + list(path.glob("*.parquet")))
        if not files:
            raise FileNotFoundError(f"No PaySim CSV/Parquet files in {path}")
        path = files[0]
    df = _read_table(path)
    out = pd.DataFrame({
        "transaction_id": [f"ps_{i}" for i in range(len(df))],
        "user_id": df["nameOrig"].astype(str),
        "recipient_id": df["nameDest"].astype(str),
        "timestamp_sec": df["step"].astype("float64") * 3600.0,
        "amount": df["amount"].astype("float64"),
        "label": df["isFraud"].astype("int8"),
        "product_cd": df["type"].astype(str),
        "card_network": "mobile_money",
        "card_type": "wallet",
        "addr1_missing": False,
        "device_type": "mobile",
        "device_id": "__MISSING__",
        "domain": str(spec.get("domain", "mobile_money_sim")),
        "currency": str(spec.get("currency", "SIM")),
    })
    return out.sort_values(["timestamp_sec", "transaction_id"], kind="mergesort").reset_index(drop=True)


def load_dataset_by_spec(spec: Mapping[str, Any], max_rows: int | None = None) -> pd.DataFrame:
    adapter = str(spec.get("adapter", "canonical_csv")).lower()
    if adapter == "ieee_cis":
        df = load_ieee_cis_normalized(Path(spec["path"]), max_rows=max_rows)
        df["transaction_id"] = df["transaction_id"].astype(str)
        df["domain"] = str(spec.get("domain", "card_not_present_usd"))
        df["currency"] = str(spec.get("currency", "USD"))
        return df[CANONICAL_COLUMNS]
    if adapter == "paysim":
        df = _load_paysim(spec)
        return df.iloc[:max_rows].copy() if max_rows else df
    df = _load_canonical(spec)
    return df.iloc[:max_rows].copy() if max_rows else df


def dataset_is_available(spec: Mapping[str, Any]) -> bool:
    p = Path(spec["path"])
    if not p.exists():
        return False
    if p.is_file():
        return True
    if spec.get("adapter") == "ieee_cis":
        return (p / "train_transaction.csv").exists()
    return any(p.glob("*.csv")) or any(p.glob("*.parquet"))
