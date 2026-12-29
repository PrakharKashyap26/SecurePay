"""Cold-start user handling and plain-language reason code tests."""
from __future__ import annotations

import pandas as pd

from ml.features.behavioral import COLD_START_TIME_GAP_SEC, build_batch_features, build_online_features
from ml.pipelines.explain import ThresholdPolicy, compute_behavioral_anomaly_score, generate_reason_codes


def test_cold_start_online_matches_batch_first_event() -> None:
    df = pd.DataFrame([
        {
            "transaction_id": 101,
            "user_id": "new_user",
            "recipient_id": "rec_a",
            "device_id": "dev_a",
            "timestamp_sec": 36000.0,
            "amount": 150.0,
            "product_cd": "W",
            "card_network": "visa",
            "card_type": "debit",
            "addr1_missing": False,
            "device_type": "mobile",
        }
    ])
    batch = build_batch_features(df).iloc[0].to_dict()
    online = build_online_features(df.iloc[0].to_dict(), {"prior_tx_count": 0})

    for key in [
        "is_cold_start",
        "user_prior_tx_count",
        "cnt_1h",
        "cnt_24h",
        "cnt_7d",
        "cnt_30d",
        "amt_ratio_to_user_mean",
        "amt_zscore_vs_user",
        "time_since_last_tx_sec",
        "is_new_recipient",
        "is_new_device",
    ]:
        assert online[key] == batch[key], f"Mismatch on {key}: {online[key]} vs {batch[key]}"

    assert online["is_cold_start"] == 1.0
    assert online["time_since_last_tx_sec"] == COLD_START_TIME_GAP_SEC


def test_cold_start_reason_code_emitted_and_safe() -> None:
    feats = build_online_features(
        {
            "transaction_id": "t1",
            "user_id": "brand_new",
            "recipient_id": "r1",
            "device_id": "d1",
            "timestamp_sec": 5000.0,
            "amount": 600.0,
        },
        {"prior_tx_count": 0},
    )
    policy = ThresholdPolicy(step_up_threshold=0.25, hold_threshold=0.55, reject_threshold=0.85)
    reasons = generate_reason_codes(feats, 0.12, policy)
    codes = [r["code"] for r in reasons]
    assert "COLD_START_USER" in codes
    assert compute_behavioral_anomaly_score(feats) >= 0.15
