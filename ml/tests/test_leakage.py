"""Leakage assertions for strictly past-only chronological feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.features.behavioral import build_batch_features, build_online_features
from ml.pipelines.data import chronological_three_way_split


def _sample_events() -> pd.DataFrame:
    return pd.DataFrame([
        {"transaction_id": 1, "user_id": "u1", "recipient_id": "r1", "device_id": "d1", "timestamp_sec": 1000.0, "amount": 100.0, "label": 0},
        {"transaction_id": 2, "user_id": "u1", "recipient_id": "r1", "device_id": "d1", "timestamp_sec": 2000.0, "amount": 120.0, "label": 0},
        {"transaction_id": 3, "user_id": "u1", "recipient_id": "r2", "device_id": "d2", "timestamp_sec": 3000.0, "amount": 500.0, "label": 1},
        {"transaction_id": 4, "user_id": "u1", "recipient_id": "r3", "device_id": "d3", "timestamp_sec": 4000.0, "amount": 9000.0, "label": 1},
        {"transaction_id": 5, "user_id": "u2", "recipient_id": "r9", "device_id": "d9", "timestamp_sec": 1500.0, "amount": 50.0, "label": 0},
    ])


def test_future_perturbation_does_not_change_past_features() -> None:
    """Mutating or appending future rows must NEVER alter features of earlier rows."""
    base = _sample_events()
    f_base = build_batch_features(base)

    perturbed = base.copy()
    perturbed.loc[perturbed["transaction_id"] == 4, "amount"] = 999999.0
    perturbed.loc[perturbed["transaction_id"] == 4, "recipient_id"] = "r_future_evil"
    perturbed.loc[perturbed["transaction_id"] == 4, "device_id"] = "d_future_evil"
    extra = pd.DataFrame([
        {"transaction_id": 99, "user_id": "u1", "recipient_id": "r_extra", "device_id": "d_extra", "timestamp_sec": 9000.0, "amount": 50000.0, "label": 1},
    ])
    perturbed = pd.concat([perturbed, extra], ignore_index=True)
    f_pert = build_batch_features(perturbed)

    early_ids = [1, 2, 3, 5]
    cols = [
        "user_prior_tx_count", "is_cold_start", "cnt_1h", "sum_1h",
        "cnt_24h", "sum_24h", "cnt_7d", "sum_7d", "cnt_30d", "sum_30d",
        "user_prior_amt_mean", "user_prior_amt_std",
        "amt_ratio_to_user_mean", "amt_zscore_vs_user",
        "time_since_last_tx_sec", "is_new_recipient", "is_new_device",
    ]
    b_early = f_base[f_base["transaction_id"].isin(early_ids)].sort_values("transaction_id")[cols].reset_index(drop=True)
    p_early = f_pert[f_pert["transaction_id"].isin(early_ids)].sort_values("transaction_id")[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(b_early, p_early)


def test_online_recent_events_filters_out_future_events() -> None:
    """build_online_features must ignore any event in recent_events with timestamp >= txn.timestamp_sec."""
    txn = {
        "transaction_id": "tx-10",
        "user_id": "u1",
        "recipient_id": "r2",
        "device_id": "d1",
        "timestamp_sec": 5000.0,
        "amount": 250.0,
    }
    past_only = {
        "recent_events": [
            {"transaction_id": "tx-1", "timestamp_sec": 1000.0, "amount": 100.0, "recipient_id": "r1", "device_id": "d1"},
            {"transaction_id": "tx-2", "timestamp_sec": 2000.0, "amount": 100.0, "recipient_id": "r1", "device_id": "d1"},
        ]
    }
    with_future = {
        "recent_events": past_only["recent_events"] + [
            {"transaction_id": "tx-same", "timestamp_sec": 5000.0, "amount": 9999.0, "recipient_id": "r2", "device_id": "d9"},
            {"transaction_id": "tx-future", "timestamp_sec": 6000.0, "amount": 88888.0, "recipient_id": "r2", "device_id": "d9"},
        ]
    }
    f1 = build_online_features(txn, past_only)
    f2 = build_online_features(txn, with_future)
    assert f1 == f2
    assert f1["user_prior_tx_count"] == 2.0
    assert f1["is_new_recipient"] == 1.0
    assert f1["is_new_device"] == 0.0


def test_chronological_three_way_split_is_strictly_ordered() -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "transaction_id": np.arange(1, 201),
        "timestamp_sec": np.arange(1, 201) * 100.0,
        "amount": rng.uniform(10, 500, size=200),
        "label": (rng.random(200) < 0.05).astype(int),
    })
    tr, va, te, meta = chronological_three_way_split(df, 0.60, 0.20)
    assert tr["timestamp_sec"].max() < va["timestamp_sec"].min()
    assert va["timestamp_sec"].max() < te["timestamp_sec"].min()
    assert meta["train_rows"] + meta["val_rows"] + meta["test_rows"] == 200
