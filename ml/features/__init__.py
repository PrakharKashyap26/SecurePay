"""Canonical feature schema constants for SecurePay ML."""
from __future__ import annotations

WINDOWS_SECONDS: dict[str, int] = {
    "1h": 3600,
    "24h": 86400,
    "7d": 7 * 86400,
    "30d": 30 * 86400,
}

# Arm A: Transaction-only baseline features (strictly available at event time, no user history)
TXN_ONLY_NUMERIC: list[str] = [
    "tx_amount",
    "tx_amount_log",
    "tx_hour_sin",
    "tx_hour_cos",
    "tx_day_of_week",
    "is_night_tx",
    "is_round_amount",
]

TXN_ONLY_CATEGORICAL: list[str] = [
    "product_cd",
    "card_network",
    "card_type",
    "addr_country_missing",
    "device_type",
]

# Behavioral features computed strictly from PAST transactions of the same entity/user
BEHAVIORAL_NUMERIC: list[str] = [
    "user_prior_tx_count",
    "is_cold_start",
    "cnt_1h",
    "sum_1h",
    "cnt_24h",
    "sum_24h",
    "cnt_7d",
    "sum_7d",
    "cnt_30d",
    "sum_30d",
    "user_prior_amt_mean",
    "user_prior_amt_std",
    "amt_ratio_to_user_mean",
    "amt_zscore_vs_user",
    "amt_ratio_to_24h_sum",
    "time_since_last_tx_sec",
    "time_since_last_tx_log",
    "is_new_recipient",
    "is_new_device",
    "unique_recipients_30d",
    "unique_devices_30d",
    "velocity_burst_1h_vs_7d",
    "cold_bucket_0",
    "cold_bucket_1_2",
    "cold_bucket_3_9",
    "cold_bucket_10_plus",
    "recipient_missing",
    "device_missing",
    "category_missing",
    "counterparty_prior_tx_count",
    "category_prior_tx_count",
    "customer_counterparty_prior_tx_count",
    "customer_category_prior_tx_count",
    "cnt_1d",
    "sum_1d",
    "rolling_7d_amount_median",
    "rolling_30d_amount_median",
    "rolling_7d_amount_mad",
    "rolling_30d_amount_mad",
    "robust_amount_zscore_7d",
    "robust_amount_zscore_30d",
    "amount_ratio_to_7d_max",
    "amount_ratio_to_30d_max",
    "cnt_1d_to_7d",
    "sum_1d_to_7d",
    "distinct_counterparties_7d",
    "distinct_counterparties_30d",
    "repeat_counterparty_gap_sec",
    "amount_ratio_x_is_new_merchant",
]

ALL_BEHAVIORAL_NUMERIC: list[str] = TXN_ONLY_NUMERIC + BEHAVIORAL_NUMERIC

# Normalized IEEE-CIS column names mapped to SecurePay canonical event schema
IEEE_CANONICAL_COLUMNS = {
    "transaction_id": "TransactionID",
    "timestamp_sec": "TransactionDT",
    "amount": "TransactionAmt",
    "label": "isFraud",
    "product_cd": "ProductCD",
    "card_network": "card4",
    "card_type": "card6",
    "device_type": "DeviceType",
    "device_id": "DeviceInfo",
}
