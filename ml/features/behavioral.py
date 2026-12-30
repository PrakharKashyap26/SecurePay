"""Strictly past-only chronological feature engineering for SecurePay.

Supports:
1. Batch feature generation for chronological train/val/test splits (`build_batch_features`).
   - Uses ONLY transactions with `timestamp_sec < current_timestamp_sec` (strictly earlier).
     Every exact-timestamp bucket is scored before any event in that bucket updates state.
   - Zero target information is ever read.
2. Single-event online scoring (`build_online_features`) from a caller-supplied
   `history_window` summary or event list, ensuring zero DB coupling for FastAPI.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import (
    ALL_BEHAVIORAL_NUMERIC,
    BEHAVIORAL_NUMERIC,
    TXN_ONLY_CATEGORICAL,
    TXN_ONLY_NUMERIC,
    WINDOWS_SECONDS,
)

# Large sentinel for time since last tx when user has zero prior history (30 days)
COLD_START_TIME_GAP_SEC = 30.0 * 86400.0
EPS = 1e-6


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _safe_str(value: Any, default: str = "__MISSING__") -> str:
    if value is None:
        return default
    if isinstance(value, float) and math.isnan(value):
        return default
    s = str(value).strip()
    return s if s else default


def compute_txn_only_features(row: Mapping[str, Any]) -> dict[str, Any]:
    """Compute transaction-only (Arm A) features for a single normalized event."""
    amt = max(_safe_float(row.get("amount"), 0.0), 0.0)
    ts = _safe_float(row.get("timestamp_sec"), 0.0)
    hour = (ts % 86400.0) / 3600.0
    day_of_week = int((ts // 86400.0) % 7)
    angle = 2.0 * math.pi * hour / 24.0
    return {
        "tx_amount": amt,
        "tx_amount_log": math.log1p(amt),
        "tx_hour_sin": math.sin(angle),
        "tx_hour_cos": math.cos(angle),
        "tx_day_of_week": float(day_of_week),
        "is_night_tx": 1.0 if (hour >= 22.0 or hour < 6.0) else 0.0,
        "is_round_amount": 1.0 if (amt >= 10.0 and abs(amt - round(amt)) < 1e-6 and int(round(amt)) % 10 == 0) else 0.0,
        "product_cd": _safe_str(row.get("product_cd")),
        "card_network": _safe_str(row.get("card_network")),
        "card_type": _safe_str(row.get("card_type")),
        "addr_country_missing": "1" if row.get("addr1_missing", False) else "0",
        "device_type": _safe_str(row.get("device_type")),
    }


@dataclass
class _EntityState:
    """Running strictly-past state for a single user/entity."""
    count: int = 0
    mean_amt: float = 0.0
    m2_amt: float = 0.0  # Welford's sum of squared deviations
    last_ts: float | None = None
    seen_recipients: set[str] = field(default_factory=set)
    seen_devices: set[str] = field(default_factory=set)
    # Deques of (ts, amount, recipient, device) kept in chronological order
    win_1h: deque[tuple[float, float]] = field(default_factory=deque)
    sum_1h: float = 0.0
    win_24h: deque[tuple[float, float]] = field(default_factory=deque)
    sum_24h: float = 0.0
    win_1d: deque[tuple[float, float]] = field(default_factory=deque)
    sum_1d: float = 0.0
    win_7d: deque[tuple[float, float, str]] = field(default_factory=deque)
    sum_7d: float = 0.0
    win_30d: deque[tuple[float, float, str, str]] = field(default_factory=deque)
    sum_30d: float = 0.0
    rec_counts_30d: dict[str, int] = field(default_factory=dict)
    rec_counts_7d: dict[str, int] = field(default_factory=dict)
    dev_counts_30d: dict[str, int] = field(default_factory=dict)
    last_recipient_ts: dict[str, float] = field(default_factory=dict)
    rolling_cache_ts: float | None = None
    rolling_cache: tuple[float, float, float, float, float, float] | None = None

    def evict(self, current_ts: float) -> None:
        cut_1h = current_ts - WINDOWS_SECONDS["1h"]
        while self.win_1h and self.win_1h[0][0] < cut_1h:
            _, a = self.win_1h.popleft()
            self.sum_1h -= a

        cut_24h = current_ts - WINDOWS_SECONDS["24h"]
        while self.win_24h and self.win_24h[0][0] < cut_24h:
            _, a = self.win_24h.popleft()
            self.sum_24h -= a

        while self.win_1d and self.win_1d[0][0] < cut_24h:
            _, a = self.win_1d.popleft()
            self.sum_1d -= a

        cut_7d = current_ts - WINDOWS_SECONDS["7d"]
        while self.win_7d and self.win_7d[0][0] < cut_7d:
            _, a, recipient = self.win_7d.popleft()
            self.sum_7d -= a
            n = self.rec_counts_7d.get(recipient, 0) - 1
            if n <= 0:
                self.rec_counts_7d.pop(recipient, None)
            else:
                self.rec_counts_7d[recipient] = n

        cut_30d = current_ts - WINDOWS_SECONDS["30d"]
        while self.win_30d and self.win_30d[0][0] < cut_30d:
            _, a, r, d = self.win_30d.popleft()
            self.sum_30d -= a
            rc = self.rec_counts_30d.get(r, 0) - 1
            if rc <= 0:
                self.rec_counts_30d.pop(r, None)
            else:
                self.rec_counts_30d[r] = rc
            dc = self.dev_counts_30d.get(d, 0) - 1
            if dc <= 0:
                self.dev_counts_30d.pop(d, None)
            else:
                self.dev_counts_30d[d] = dc

    def score_current(
        self,
        ts: float,
        amt: float,
        recipient: str,
        device: str,
    ) -> dict[str, float]:
        """Compute strictly past-only behavioral features BEFORE updating state."""
        self.evict(ts)
        is_cold = 1.0 if self.count == 0 else 0.0

        prior_mean = self.mean_amt if self.count > 0 else amt
        if self.count >= 2:
            variance = max(self.m2_amt / (self.count - 1), 0.0)
            prior_std = math.sqrt(variance)
        else:
            prior_std = 0.0

        if self.count == 0:
            amt_ratio = 1.0
            amt_z = 0.0
            time_gap = COLD_START_TIME_GAP_SEC
            is_new_rec = 1.0
            is_new_dev = 1.0
        else:
            amt_ratio = amt / max(prior_mean, 1.0)
            if prior_std > EPS:
                amt_z = (amt - prior_mean) / prior_std
            else:
                amt_z = 0.0 if abs(amt - prior_mean) <= EPS else math.copysign(min(abs(amt - prior_mean) / max(prior_mean, 1.0), 10.0), amt - prior_mean)
            time_gap = max(ts - (self.last_ts if self.last_ts is not None else ts), 0.0)
            is_new_rec = 0.0 if recipient in self.seen_recipients else 1.0
            is_new_dev = 0.0 if device in self.seen_devices else 1.0

        cnt_1h = float(len(self.win_1h))
        cnt_24h = float(len(self.win_24h))
        cnt_7d = float(len(self.win_7d))
        cnt_30d = float(len(self.win_30d))

        sum_1h = max(self.sum_1h, 0.0)
        sum_24h = max(self.sum_24h, 0.0)
        sum_7d = max(self.sum_7d, 0.0)
        sum_30d = max(self.sum_30d, 0.0)
        if self.rolling_cache_ts != ts or self.rolling_cache is None:
            prior_7d_amounts = [entry[1] for entry in self.win_7d]
            prior_30d_amounts = [entry[1] for entry in self.win_30d]
            median_7d = float(np.median(prior_7d_amounts)) if prior_7d_amounts else 0.0
            median_30d = float(np.median(prior_30d_amounts)) if prior_30d_amounts else 0.0
            mad_7d = float(np.median(np.abs(np.asarray(prior_7d_amounts) - median_7d))) if prior_7d_amounts else 0.0
            mad_30d = float(np.median(np.abs(np.asarray(prior_30d_amounts) - median_30d))) if prior_30d_amounts else 0.0
            max_7d = max(prior_7d_amounts, default=0.0)
            max_30d = max(prior_30d_amounts, default=0.0)
            self.rolling_cache_ts = ts
            self.rolling_cache = (median_7d, median_30d, mad_7d, mad_30d, max_7d, max_30d)
        else:
            median_7d, median_30d, mad_7d, mad_30d, max_7d, max_30d = self.rolling_cache
        robust_z_7d = (amt - median_7d) / (1.4826 * mad_7d) if mad_7d > EPS else 0.0
        robust_z_30d = (amt - median_30d) / (1.4826 * mad_30d) if mad_30d > EPS else 0.0
        repeat_gap = ts - self.last_recipient_ts[recipient] if recipient in self.last_recipient_ts else COLD_START_TIME_GAP_SEC
        cnt_1d = float(len(self.win_1d))
        sum_1d = max(self.sum_1d, 0.0)

        # Hourly rate in 1h vs average hourly rate over 7d
        avg_hourly_7d = cnt_7d / (7.0 * 24.0)
        burst_ratio = (cnt_1h + 1.0) / (avg_hourly_7d + 1.0)

        return {
            "user_prior_tx_count": float(self.count),
            "is_cold_start": is_cold,
            "cnt_1h": cnt_1h,
            "sum_1h": sum_1h,
            "cnt_24h": cnt_24h,
            "sum_24h": sum_24h,
            "cnt_1d": cnt_1d,
            "sum_1d": sum_1d,
            "cnt_7d": cnt_7d,
            "sum_7d": sum_7d,
            "cnt_30d": cnt_30d,
            "sum_30d": sum_30d,
            "user_prior_amt_mean": prior_mean,
            "user_prior_amt_std": prior_std,
            "amt_ratio_to_user_mean": float(min(max(amt_ratio, 0.0), 100.0)),
            "amt_zscore_vs_user": float(min(max(amt_z, -10.0), 25.0)),
            "amt_ratio_to_24h_sum": float(min(amt / max(sum_24h, 1.0), 100.0)) if cnt_24h > 0 else 1.0,
            "time_since_last_tx_sec": time_gap,
            "time_since_last_tx_log": math.log1p(time_gap),
            "is_new_recipient": is_new_rec,
            "is_new_device": is_new_dev,
            "unique_recipients_30d": float(len(self.rec_counts_30d)),
            "unique_devices_30d": float(len(self.dev_counts_30d)),
            "velocity_burst_1h_vs_7d": float(min(burst_ratio, 50.0)),
            "rolling_7d_amount_median": median_7d,
            "rolling_30d_amount_median": median_30d,
            "rolling_7d_amount_mad": mad_7d,
            "rolling_30d_amount_mad": mad_30d,
            "robust_amount_zscore_7d": float(min(max(robust_z_7d, -25.0), 25.0)),
            "robust_amount_zscore_30d": float(min(max(robust_z_30d, -25.0), 25.0)),
            "amount_ratio_to_7d_max": float(min(amt / max(max_7d, 1.0), 100.0)),
            "amount_ratio_to_30d_max": float(min(amt / max(max_30d, 1.0), 100.0)),
            "cnt_1d_to_7d": cnt_1d / cnt_7d if cnt_7d > 0 else 0.0,
            "sum_1d_to_7d": sum_1d / sum_7d if sum_7d > 0 else 0.0,
            "distinct_counterparties_7d": float(len(self.rec_counts_7d)),
            "distinct_counterparties_30d": float(len(self.rec_counts_30d)),
            "repeat_counterparty_gap_sec": max(float(repeat_gap), 0.0),
            "amount_ratio_x_is_new_merchant": float(min(max(amt_ratio, 0.0), 100.0) * is_new_rec),
        }

    def update(self, ts: float, amt: float, recipient: str, device: str) -> None:
        """Update running state AFTER the current transaction has been scored."""
        self.count += 1
        delta = amt - self.mean_amt
        self.mean_amt += delta / self.count
        delta2 = amt - self.mean_amt
        self.m2_amt += delta * delta2

        self.last_ts = ts
        self.seen_recipients.add(recipient)
        self.seen_devices.add(device)

        self.win_1h.append((ts, amt))
        self.sum_1h += amt
        self.win_24h.append((ts, amt))
        self.sum_24h += amt
        self.win_1d.append((ts, amt))
        self.sum_1d += amt
        self.win_7d.append((ts, amt, recipient))
        self.sum_7d += amt
        self.rec_counts_7d[recipient] = self.rec_counts_7d.get(recipient, 0) + 1
        self.win_30d.append((ts, amt, recipient, device))
        self.sum_30d += amt
        self.rec_counts_30d[recipient] = self.rec_counts_30d.get(recipient, 0) + 1
        self.dev_counts_30d[device] = self.dev_counts_30d.get(device, 0) + 1
        self.last_recipient_ts[recipient] = ts


def build_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute past-only features in chronological timestamp buckets.

    Required columns:
      - `transaction_id`, `user_id`, `timestamp_sec`, `amount`
    Optional columns:
      - `recipient_id`, `device_id`, `product_cd`, `category`, `card_network`,
        `card_type`, `addr1_missing`, `device_type`

    Returns a DataFrame indexed identically to the chronologically sorted input,
    containing `transaction_id`, `user_id`, `timestamp_sec`, all Arm A & Arm B
    features, and `label` if present in `df`.
    """
    required = {"transaction_id", "user_id", "timestamp_sec", "amount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {sorted(missing)}")

    # A timestamp is the atomic scoring bucket. Do not sort ties by an ID or
    # update state within a bucket: all events at t see exactly the state from
    # timestamps < t, then the entire bucket is applied to history.
    ordered = df.sort_values("timestamp_sec", kind="mergesort").reset_index(drop=True)

    states: dict[str, _EntityState] = {}
    records: list[dict[str, Any]] = []

    has_label = "label" in ordered.columns
    user_ids = ordered["user_id"].astype(str).tolist()
    tx_ids = ordered["transaction_id"].tolist()
    timestamps = ordered["timestamp_sec"].to_numpy(dtype=np.float64)
    amounts = ordered["amount"].to_numpy(dtype=np.float64)
    recipients = (
        ordered["recipient_id"].fillna("__MISSING__").astype(str).tolist()
        if "recipient_id" in ordered.columns
        else ["__MISSING__"] * len(ordered)
    )
    devices = (
        ordered["device_id"].fillna("__MISSING__").astype(str).tolist()
        if "device_id" in ordered.columns
        else ["__MISSING__"] * len(ordered)
    )
    product_cds = (
        ordered["product_cd"].fillna("__MISSING__").astype(str).tolist()
        if "product_cd" in ordered.columns
        else ["__MISSING__"] * len(ordered)
    )
    card_networks = (
        ordered["card_network"].fillna("__MISSING__").astype(str).tolist()
        if "card_network" in ordered.columns
        else ["__MISSING__"] * len(ordered)
    )
    card_types = (
        ordered["card_type"].fillna("__MISSING__").astype(str).tolist()
        if "card_type" in ordered.columns
        else ["__MISSING__"] * len(ordered)
    )
    addr_missing = (
        ordered["addr1_missing"].fillna(False).astype(bool).tolist()
        if "addr1_missing" in ordered.columns
        else [False] * len(ordered)
    )
    device_types = (
        ordered["device_type"].fillna("__MISSING__").astype(str).tolist()
        if "device_type" in ordered.columns
        else ["__MISSING__"] * len(ordered)
    )
    categories = (
        ordered["category"].fillna("__MISSING__").astype(str).tolist()
        if "category" in ordered.columns
        else product_cds
    )
    labels = ordered["label"].to_numpy(dtype=np.int8) if has_label else None
    # Counts are deliberately label-free. These cross-entity states expose
    # prior merchant/category activity and user-specific affinity only.
    counterparty_count: dict[str, int] = {}
    category_count: dict[str, int] = {}
    user_counterparty_count: dict[tuple[str, str], int] = {}
    user_category_count: dict[tuple[str, str], int] = {}

    bucket_start = 0
    while bucket_start < len(ordered):
        ts = float(timestamps[bucket_start])
        bucket_end = bucket_start + 1
        while bucket_end < len(ordered) and float(timestamps[bucket_end]) == ts:
            bucket_end += 1
        bucket_updates: list[tuple[int, str, str, str, float]] = []

        for i in range(bucket_start, bucket_end):
            uid = user_ids[i]
            amt = max(float(amounts[i]) if math.isfinite(amounts[i]) else 0.0, 0.0)
            rec, dev, cat = recipients[i], devices[i], categories[i]
            state = states.setdefault(uid, _EntityState())
            behav = state.score_current(ts, amt, rec, dev)
            prior_count = int(behav["user_prior_tx_count"])
            bucket = ("0" if prior_count == 0 else "1_2" if prior_count < 3
                      else "3_9" if prior_count < 10 else "10_plus")
            behav.update({
                "cold_bucket_0": float(bucket == "0"),
                "cold_bucket_1_2": float(bucket == "1_2"),
                "cold_bucket_3_9": float(bucket == "3_9"),
                "cold_bucket_10_plus": float(bucket == "10_plus"),
                "recipient_missing": float(rec == "__MISSING__"),
                "device_missing": float(dev == "__MISSING__"),
                "category_missing": float(cat == "__MISSING__"),
                "counterparty_prior_tx_count": float(counterparty_count.get(rec, 0)),
                "category_prior_tx_count": float(category_count.get(cat, 0)),
                "customer_counterparty_prior_tx_count": float(user_counterparty_count.get((uid, rec), 0)),
                "customer_category_prior_tx_count": float(user_category_count.get((uid, cat), 0)),
            })

            hour = (ts % 86400.0) / 3600.0
            day_of_week = int((ts // 86400.0) % 7)
            angle = 2.0 * math.pi * hour / 24.0
            row_out: dict[str, Any] = {
                "transaction_id": tx_ids[i], "user_id": uid, "timestamp_sec": ts,
                "tx_amount": amt, "tx_amount_log": math.log1p(amt),
                "tx_hour_sin": math.sin(angle), "tx_hour_cos": math.cos(angle),
                "tx_day_of_week": float(day_of_week),
                "is_night_tx": 1.0 if (hour >= 22.0 or hour < 6.0) else 0.0,
                "is_round_amount": 1.0 if (amt >= 10.0 and abs(amt - round(amt)) < 1e-6 and int(round(amt)) % 10 == 0) else 0.0,
                "product_cd": product_cds[i], "card_network": card_networks[i],
                "card_type": card_types[i], "addr_country_missing": "1" if addr_missing[i] else "0",
                "device_type": device_types[i], "category": cat, "cold_start_bucket": bucket,
            }
            row_out.update(behav)
            if has_label and labels is not None:
                row_out["label"] = int(labels[i])
            records.append(row_out)
            bucket_updates.append((i, uid, rec, dev, amt))

        # Apply the full timestamp bucket only after every score at t exists.
        # Labels are intentionally absent from this update path.
        for i, uid, rec, dev, amt in bucket_updates:
            states[uid].update(ts, amt, rec, dev)
            cat = categories[i]
            counterparty_count[rec] = counterparty_count.get(rec, 0) + 1
            category_count[cat] = category_count.get(cat, 0) + 1
            user_counterparty_count[(uid, rec)] = user_counterparty_count.get((uid, rec), 0) + 1
            user_category_count[(uid, cat)] = user_category_count.get((uid, cat), 0) + 1
        bucket_start = bucket_end

    return pd.DataFrame.from_records(records)


def build_online_features(
    txn: Mapping[str, Any],
    user_history_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Arm A + Arm B features for a single event from caller-supplied history.

    Supports two ways to supply context (zero DB coupling):
      - Pre-aggregated `user_history_summary` fields (`prior_tx_count`, `cnt_1h`, `sum_1h`,
        `cnt_24h`, `sum_24h`, `cnt_7d`, `sum_7d`, `cnt_30d`, `sum_30d`, `prior_amt_mean`,
        `prior_amt_std`, `time_since_last_tx_sec`, `known_recipients`, `known_devices`,
        `unique_recipients_30d`, `unique_devices_30d`).
      - Optional `recent_events` list inside `user_history_summary`, strictly filtered to
        `event["timestamp_sec"] < txn["timestamp_sec"]`. If provided, rolling stats are
        recomputed strictly from those past events.
    """
    base = compute_txn_only_features(txn)
    amt = float(base["tx_amount"])
    ts = _safe_float(txn.get("timestamp_sec"), 0.0)
    recipient = _safe_str(txn.get("recipient_id"))
    device = _safe_str(txn.get("device_id"))

    hist = user_history_summary or {}
    recent_events: Sequence[Mapping[str, Any]] | None = hist.get("recent_events")

    if recent_events is not None:
        state = _EntityState()
        # Filter strictly to past events and sort chronologically
        past = [
            e for e in recent_events
            if _safe_float(e.get("timestamp_sec"), float("inf")) < ts
        ]
        past.sort(key=lambda e: (_safe_float(e.get("timestamp_sec"), 0.0), str(e.get("transaction_id", ""))))
        for e in past:
            state.update(
                _safe_float(e.get("timestamp_sec"), 0.0),
                max(_safe_float(e.get("amount"), 0.0), 0.0),
                _safe_str(e.get("recipient_id")),
                _safe_str(e.get("device_id")),
            )
        behav = state.score_current(ts, amt, recipient, device)
    else:
        prior_count = max(int(_safe_float(hist.get("prior_tx_count"), 0.0)), 0)
        is_cold = 1.0 if prior_count == 0 else 0.0

        prior_mean = _safe_float(hist.get("prior_amt_mean"), amt) if prior_count > 0 else amt
        prior_std = max(_safe_float(hist.get("prior_amt_std"), 0.0), 0.0) if prior_count >= 2 else 0.0

        cnt_1h = max(_safe_float(hist.get("cnt_1h"), 0.0), 0.0)
        sum_1h = max(_safe_float(hist.get("sum_1h"), 0.0), 0.0)
        cnt_24h = max(_safe_float(hist.get("cnt_24h"), 0.0), 0.0)
        sum_24h = max(_safe_float(hist.get("sum_24h"), 0.0), 0.0)
        cnt_7d = max(_safe_float(hist.get("cnt_7d"), 0.0), 0.0)
        sum_7d = max(_safe_float(hist.get("sum_7d"), 0.0), 0.0)
        cnt_30d = max(_safe_float(hist.get("cnt_30d"), 0.0), 0.0)
        sum_30d = max(_safe_float(hist.get("sum_30d"), 0.0), 0.0)

        if prior_count == 0:
            amt_ratio = 1.0
            amt_z = 0.0
            time_gap = COLD_START_TIME_GAP_SEC
            is_new_rec = 1.0
            is_new_dev = 1.0
        else:
            amt_ratio = amt / max(prior_mean, 1.0)
            if prior_std > EPS:
                amt_z = (amt - prior_mean) / prior_std
            else:
                amt_z = 0.0 if abs(amt - prior_mean) <= EPS else math.copysign(
                    min(abs(amt - prior_mean) / max(prior_mean, 1.0), 10.0), amt - prior_mean
                )
            raw_gap = hist.get("time_since_last_tx_sec")
            time_gap = COLD_START_TIME_GAP_SEC if raw_gap is None else max(_safe_float(raw_gap, 0.0), 0.0)

            if "is_new_recipient" in hist and hist["is_new_recipient"] is not None:
                is_new_rec = 1.0 if bool(hist["is_new_recipient"]) else 0.0
            else:
                known_rec = {str(r) for r in (hist.get("known_recipients") or [])}
                is_new_rec = 0.0 if recipient in known_rec else 1.0

            if "is_new_device" in hist and hist["is_new_device"] is not None:
                is_new_dev = 1.0 if bool(hist["is_new_device"]) else 0.0
            else:
                known_dev = {str(d) for d in (hist.get("known_devices") or [])}
                is_new_dev = 0.0 if device in known_dev else 1.0

        avg_hourly_7d = cnt_7d / (7.0 * 24.0)
        burst_ratio = (cnt_1h + 1.0) / (avg_hourly_7d + 1.0)

        behav = {
            "user_prior_tx_count": float(prior_count),
            "is_cold_start": is_cold,
            "cnt_1h": cnt_1h,
            "sum_1h": sum_1h,
            "cnt_24h": cnt_24h,
            "sum_24h": sum_24h,
            "cnt_7d": cnt_7d,
            "sum_7d": sum_7d,
            "cnt_30d": cnt_30d,
            "sum_30d": sum_30d,
            "user_prior_amt_mean": prior_mean,
            "user_prior_amt_std": prior_std,
            "amt_ratio_to_user_mean": float(min(max(amt_ratio, 0.0), 100.0)),
            "amt_zscore_vs_user": float(min(max(amt_z, -10.0), 25.0)),
            "amt_ratio_to_24h_sum": float(min(amt / max(sum_24h, 1.0), 100.0)) if cnt_24h > 0 else 1.0,
            "time_since_last_tx_sec": time_gap,
            "time_since_last_tx_log": math.log1p(time_gap),
            "is_new_recipient": is_new_rec,
            "is_new_device": is_new_dev,
            "unique_recipients_30d": max(_safe_float(hist.get("unique_recipients_30d"), cnt_30d), 0.0),
            "unique_devices_30d": max(_safe_float(hist.get("unique_devices_30d"), 1.0 if prior_count > 0 else 0.0), 0.0),
            "velocity_burst_1h_vs_7d": float(min(burst_ratio, 50.0)),
            "cold_bucket_0": float(prior_count == 0),
            "cold_bucket_1_2": float(0 < prior_count < 3),
            "cold_bucket_3_9": float(3 <= prior_count < 10),
            "cold_bucket_10_plus": float(prior_count >= 10),
            "recipient_missing": float(recipient == "__MISSING__"),
            "device_missing": float(device == "__MISSING__"),
            "category_missing": float(_safe_str(txn.get("category", txn.get("product_cd"))) == "__MISSING__"),
            "counterparty_prior_tx_count": max(_safe_float(hist.get("counterparty_prior_tx_count"), 0.0), 0.0),
            "category_prior_tx_count": max(_safe_float(hist.get("category_prior_tx_count"), 0.0), 0.0),
            "customer_counterparty_prior_tx_count": max(_safe_float(hist.get("customer_counterparty_prior_tx_count"), 0.0), 0.0),
            "customer_category_prior_tx_count": max(_safe_float(hist.get("customer_category_prior_tx_count"), 0.0), 0.0),
            "cnt_1d": max(_safe_float(hist.get("cnt_1d"), cnt_24h), 0.0),
            "sum_1d": max(_safe_float(hist.get("sum_1d"), sum_24h), 0.0),
            "rolling_7d_amount_median": max(_safe_float(hist.get("rolling_7d_amount_median"), prior_mean), 0.0),
            "rolling_30d_amount_median": max(_safe_float(hist.get("rolling_30d_amount_median"), prior_mean), 0.0),
            "rolling_7d_amount_mad": max(_safe_float(hist.get("rolling_7d_amount_mad"), prior_std), 0.0),
            "rolling_30d_amount_mad": max(_safe_float(hist.get("rolling_30d_amount_mad"), prior_std), 0.0),
            "robust_amount_zscore_7d": _safe_float(hist.get("robust_amount_zscore_7d"), 0.0),
            "robust_amount_zscore_30d": _safe_float(hist.get("robust_amount_zscore_30d"), 0.0),
            "amount_ratio_to_7d_max": float(min(amt / max(_safe_float(hist.get("rolling_7d_amount_max"), 0.0), 1.0), 100.0)),
            "amount_ratio_to_30d_max": float(min(amt / max(_safe_float(hist.get("rolling_30d_amount_max"), 0.0), 1.0), 100.0)),
            "cnt_1d_to_7d": max(_safe_float(hist.get("cnt_1d"), cnt_24h), 0.0) / cnt_7d if cnt_7d > 0 else 0.0,
            "sum_1d_to_7d": max(_safe_float(hist.get("sum_1d"), sum_24h), 0.0) / sum_7d if sum_7d > 0 else 0.0,
            "distinct_counterparties_7d": max(_safe_float(hist.get("distinct_counterparties_7d"), 0.0), 0.0),
            "distinct_counterparties_30d": max(_safe_float(hist.get("distinct_counterparties_30d"), cnt_30d), 0.0),
            "repeat_counterparty_gap_sec": max(_safe_float(hist.get("repeat_counterparty_gap_sec"), COLD_START_TIME_GAP_SEC), 0.0),
            "amount_ratio_x_is_new_merchant": float(min(max(amt_ratio, 0.0), 100.0) * is_new_rec),
        }

    prior_count = int(_safe_float(behav.get("user_prior_tx_count"), 0.0))
    behav.update({
        "cold_bucket_0": float(prior_count == 0),
        "cold_bucket_1_2": float(0 < prior_count < 3),
        "cold_bucket_3_9": float(3 <= prior_count < 10),
        "cold_bucket_10_plus": float(prior_count >= 10),
        "recipient_missing": float(recipient == "__MISSING__"),
        "device_missing": float(device == "__MISSING__"),
        "category_missing": float(_safe_str(txn.get("category", txn.get("product_cd"))) == "__MISSING__"),
        "counterparty_prior_tx_count": max(_safe_float(hist.get("counterparty_prior_tx_count"), 0.0), 0.0),
        "category_prior_tx_count": max(_safe_float(hist.get("category_prior_tx_count"), 0.0), 0.0),
        "customer_counterparty_prior_tx_count": max(_safe_float(hist.get("customer_counterparty_prior_tx_count"), 0.0), 0.0),
        "customer_category_prior_tx_count": max(_safe_float(hist.get("customer_category_prior_tx_count"), 0.0), 0.0),
    })
    out = dict(base)
    out.update(behav)
    return out


__all__ = [
    "TXN_ONLY_NUMERIC",
    "TXN_ONLY_CATEGORICAL",
    "BEHAVIORAL_NUMERIC",
    "ALL_BEHAVIORAL_NUMERIC",
    "COLD_START_TIME_GAP_SEC",
    "compute_txn_only_features",
    "build_batch_features",
    "build_online_features",
]
