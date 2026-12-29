"""Timestamp-bucket replay invariants for tied observations."""
from __future__ import annotations

import pandas as pd

from ml.features.behavioral import build_batch_features


def _by_id(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_index("transaction_id").sort_index()


def test_abr1r2r3_ties_are_permutation_invariant_and_score_before_update() -> None:
    # A is prior history. B and R1/R2/R3 share t=2 and must all see only A.
    # The following event sees the whole tied bucket, independent of row IDs.
    events = pd.DataFrame([
        {"transaction_id": "A", "user_id": "u", "timestamp_sec": 1, "amount": 10, "recipient_id": "r0", "device_id": "d0", "product_cd": "food", "label": 0},
        {"transaction_id": "B", "user_id": "u", "timestamp_sec": 2, "amount": 20, "recipient_id": "r1", "device_id": "d1", "product_cd": "travel", "label": 1},
        {"transaction_id": "R1", "user_id": "u", "timestamp_sec": 2, "amount": 21, "recipient_id": "r1", "device_id": "d1", "product_cd": "travel", "label": 0},
        {"transaction_id": "R2", "user_id": "u", "timestamp_sec": 2, "amount": 22, "recipient_id": "r2", "device_id": "d2", "product_cd": "travel", "label": 0},
        {"transaction_id": "R3", "user_id": "u", "timestamp_sec": 2, "amount": 23, "recipient_id": "r3", "device_id": "d3", "product_cd": "travel", "label": 1},
        {"transaction_id": "NEXT", "user_id": "u", "timestamp_sec": 3, "amount": 24, "recipient_id": "r1", "device_id": "d1", "product_cd": "travel", "label": 0},
    ])
    first = _by_id(build_batch_features(events))
    permuted = _by_id(build_batch_features(events.sample(frac=1, random_state=51)))
    cols = ["user_prior_tx_count", "customer_counterparty_prior_tx_count",
            "customer_category_prior_tx_count", "is_new_recipient", "cold_bucket_0",
            "cold_bucket_1_2", "cold_bucket_3_9", "cold_bucket_10_plus"]
    pd.testing.assert_frame_equal(first[cols], permuted[cols])
    assert first.loc[["B", "R1", "R2", "R3"], "user_prior_tx_count"].tolist() == [1.0] * 4
    assert first.loc["NEXT", "user_prior_tx_count"] == 5.0
    assert first.loc["NEXT", "customer_counterparty_prior_tx_count"] == 2.0
    assert first.loc["NEXT", "customer_category_prior_tx_count"] == 4.0


def test_banksim_duplicate_same_day_payments_aggregate_before_next_day() -> None:
    events = pd.DataFrame([
        {"transaction_id": "bs-a", "user_id": "customer", "timestamp_sec": 86400,
         "amount": 80, "recipient_id": "merchant", "product_cd": "food", "label": 0},
        {"transaction_id": "bs-b", "user_id": "customer", "timestamp_sec": 86400,
         "amount": 90, "recipient_id": "merchant", "product_cd": "food", "label": 1},
        {"transaction_id": "bs-next-day", "user_id": "customer", "timestamp_sec": 172800,
         "amount": 70, "recipient_id": "merchant", "product_cd": "food", "label": 0},
    ])
    features = _by_id(build_batch_features(events))
    assert features.loc[["bs-a", "bs-b"], "user_prior_tx_count"].tolist() == [0.0, 0.0]
    assert features.loc["bs-next-day", "user_prior_tx_count"] == 2.0
    assert features.loc["bs-next-day", "customer_counterparty_prior_tx_count"] == 2.0
    assert features.loc["bs-next-day", "customer_category_prior_tx_count"] == 2.0


def test_future_mutation_and_label_mutation_do_not_change_prior_features() -> None:
    events = pd.DataFrame([
        {"transaction_id": "a", "user_id": "u", "timestamp_sec": 10, "amount": 10, "recipient_id": "r", "product_cd": "food", "label": 0},
        {"transaction_id": "b", "user_id": "u", "timestamp_sec": 20, "amount": 20, "recipient_id": "s", "product_cd": "travel", "label": 0},
        {"transaction_id": "c", "user_id": "u", "timestamp_sec": 30, "amount": 30, "recipient_id": "t", "product_cd": "cash", "label": 1},
    ])
    mutated = events.copy()
    mutated.loc[mutated.transaction_id == "c", ["amount", "recipient_id", "product_cd", "label"]] = [999999, "future", "future-category", 0]
    mutated.loc[mutated.transaction_id == "a", "label"] = 1
    base = _by_id(build_batch_features(events))
    changed = _by_id(build_batch_features(mutated))
    cols = ["user_prior_tx_count", "user_prior_amt_mean", "cnt_1h",
            "customer_counterparty_prior_tx_count", "customer_category_prior_tx_count",
            "rolling_7d_amount_median", "rolling_30d_amount_mad",
            "amount_ratio_to_30d_max", "repeat_counterparty_gap_sec"]
    pd.testing.assert_frame_equal(base.loc[["a", "b"], cols], changed.loc[["a", "b"], cols])
