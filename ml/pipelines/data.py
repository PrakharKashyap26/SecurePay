"""Data loading and canonical normalization for IEEE-CIS (SecurePay offline research).

Note: IEEE-CIS is anonymized card-not-present competition data, not live UPI or bank data.
We construct a deterministic pseudo-user key (`card1` + `addr1`) to exercise past-only
behavioral history features without claiming it represents a verified bank customer ID.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

TX_COLS = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card4",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
]

ID_COLS = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
]


def load_ieee_cis_normalized(
    data_dir: Path,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load IEEE-CIS train tables with minimal memory footprint and normalize to canonical event schema."""
    tx_path = data_dir / "train_transaction.csv"
    id_path = data_dir / "train_identity.csv"
    if not tx_path.exists():
        raise FileNotFoundError(f"Missing IEEE-CIS transaction table: {tx_path}")

    tx = pd.read_csv(tx_path, usecols=TX_COLS, nrows=max_rows, low_memory=False)
    if id_path.exists():
        identity = pd.read_csv(id_path, usecols=ID_COLS, low_memory=False)
        df = tx.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    else:
        df = tx.copy()
        df["DeviceType"] = pd.NA
        df["DeviceInfo"] = pd.NA

    # Construct deterministic pseudonymous entity key from card1 + addr1
    c1 = df["card1"].fillna(-1).astype("Int64").astype(str)
    a1 = df["addr1"].fillna(-1).astype("Int64").astype(str)
    user_id = "u_" + c1 + "_" + a1

    # Construct deterministic pseudonymous recipient proxy (ProductCD + P_emaildomain)
    pcd = df["ProductCD"].fillna("UNK").astype(str)
    em = df["P_emaildomain"].fillna("UNK").astype(str)
    recipient_id = "r_" + pcd + "_" + em

    norm = pd.DataFrame({
        "transaction_id": df["TransactionID"].astype("int64"),
        "user_id": user_id,
        "recipient_id": recipient_id,
        "timestamp_sec": df["TransactionDT"].astype("float64"),
        "amount": df["TransactionAmt"].astype("float64"),
        "label": df["isFraud"].astype("int8"),
        "product_cd": df["ProductCD"].fillna("__MISSING__").astype(str),
        "card_network": df["card4"].fillna("__MISSING__").astype(str),
        "card_type": df["card6"].fillna("__MISSING__").astype(str),
        "addr1_missing": df["addr1"].isna(),
        "device_type": df["DeviceType"].fillna("__MISSING__").astype(str),
        "device_id": df["DeviceInfo"].fillna("__MISSING__").astype(str),
    })

    norm = norm.sort_values(["timestamp_sec", "transaction_id"], kind="mergesort").reset_index(drop=True)
    return norm


def chronological_three_way_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Split strictly chronologically by `timestamp_sec` into train / val / test.

    Guarantees: max(train.ts) < min(val.ts) <= max(val.ts) < min(test.ts)
    (using quantile cutoffs on unique-or-row timestamps, strictly non-overlapping).
    """
    if not (0.1 < train_frac < 0.9 and 0.05 < val_frac < 0.5 and train_frac + val_frac < 0.95):
        raise ValueError("Invalid split fractions.")

    t_train_end = float(df["timestamp_sec"].quantile(train_frac))
    t_val_end = float(df["timestamp_sec"].quantile(train_frac + val_frac))

    train = df[df["timestamp_sec"] < t_train_end].copy()
    val = df[(df["timestamp_sec"] >= t_train_end) & (df["timestamp_sec"] < t_val_end)].copy()
    test = df[df["timestamp_sec"] >= t_val_end].copy()

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise RuntimeError("Chronological split produced an empty partition.")

    meta = {
        "train_end_ts": t_train_end,
        "val_end_ts": t_val_end,
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "train_fraud_rate": float(train["label"].mean()),
        "val_fraud_rate": float(val["label"].mean()),
        "test_fraud_rate": float(test["label"].mean()),
    }
    return train, val, test, meta
