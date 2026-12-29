"""Generate synthetic SecurePay digital-wallet users and concrete API demo payloads.

Generates:
  1. `ml/data/synthetic_events.csv` — 400 users over 90 days with 3 archetypes
     (`student`, `salaried`, `merchant`), ~1.5% fraud across account takeover,
     velocity burst, and odd-hour new-recipient scenarios, plus legitimate spikes.
  2. `ml/data/demo_payloads.json` — 5 concrete `/v1/score` payloads:
     - Payload 1: Cold-start brand-new user (₹600 transfer)
     - Payload 2: Merchant routine ₹15,000 transfer (expected APPROVE / low risk)
     - Payload 3: Student unusual ₹15,000 transfer (same ₹15,000 amount! new recipient + new device + odd hour -> higher risk / STEP_UP or HOLD)
     - Payload 4: Velocity burst attack (6 txns in last 1h, rapid repeat)
     - Payload 5: Account takeover / odd-hour large transfer from new device to new recipient

Run:
    python -m ml.data.generate_synthetic_users
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = Path(__file__).resolve().parents[2] / "data" / "sources" / "synthetic_inr"


def generate_events(n_users: int = 400, days: int = 90, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    archetypes = ["student", "salaried", "merchant"]
    weights = [0.40, 0.40, 0.20]

    # Amount & frequency profiles (INR)
    profiles = {
        "student": {"mean_log": 5.5, "std_log": 0.65, "daily_rate": 0.8, "n_rec": 6, "n_dev": 2},
        "salaried": {"mean_log": 7.6, "std_log": 0.70, "daily_rate": 1.2, "n_rec": 10, "n_dev": 2},
        "merchant": {"mean_log": 9.4, "std_log": 0.55, "daily_rate": 2.4, "n_rec": 18, "n_dev": 3},
    }

    rows: list[dict] = []
    tx_id = 1
    total_sec = days * 86400

    for u in range(n_users):
        arch = str(rng.choice(archetypes, p=weights))
        prof = profiles[arch]
        user_id = f"syn_{arch}_{u:04d}"
        known_recs = [f"rec_{arch}_{u:04d}_{j}" for j in range(prof["n_rec"])]
        known_devs = [f"dev_{arch}_{u:04d}_{j}" for j in range(prof["n_dev"])]

        n_legit = max(int(rng.poisson(prof["daily_rate"] * days)), 5)
        timestamps = np.sort(rng.uniform(0, total_sec, size=n_legit))

        for ts in timestamps:
            amt = float(np.clip(rng.lognormal(prof["mean_log"], prof["std_log"]), 20.0, 250000.0))
            rec = str(rng.choice(known_recs))
            dev = str(rng.choice(known_devs))
            scenario = "legit"
            # Occasional legitimate high-value spike (e.g., rent, tuition, inventory)
            if rng.random() < 0.025:
                amt = round(amt * float(rng.uniform(3.0, 5.0)), 2)
                scenario = "legit_spike"

            rows.append({
                "transaction_id": tx_id,
                "user_id": user_id,
                "archetype": arch,
                "recipient_id": rec,
                "device_id": dev,
                "timestamp_sec": round(float(ts), 1),
                "amount": round(amt, 2),
                "product_cd": "W" if arch != "merchant" else "H",
                "card_network": "visa" if u % 2 == 0 else "mastercard",
                "card_type": "debit" if arch == "student" else "credit",
                "device_type": "mobile",
                "addr1_missing": False,
                "scenario": scenario,
                "label": 0,
            })
            tx_id += 1

        # Inject ~1.5% fraud across 3 realistic attack scenarios
        base_amt = float(np.exp(prof["mean_log"]))
        if rng.random() < 0.75:
            attack = str(rng.choice(["takeover", "velocity_burst", "odd_hour_new_recipient"], p=[0.25, 0.50, 0.25]))
            start_ts = float(rng.uniform(14 * 86400, total_sec - 3600))

            if attack == "velocity_burst":
                burst_n = int(rng.integers(3, 6))
                for k in range(burst_n):
                    rows.append({
                        "transaction_id": tx_id,
                        "user_id": user_id,
                        "archetype": arch,
                        "recipient_id": f"rec_mule_{u}_{k}",
                        "device_id": f"dev_unknown_{u}",
                        "timestamp_sec": round(start_ts + k * float(rng.uniform(30, 180)), 1),
                        "amount": round(base_amt * float(rng.uniform(2.5, 6.0)), 2),
                        "product_cd": "C",
                        "card_network": "visa",
                        "card_type": "credit",
                        "device_type": "desktop",
                        "addr1_missing": True,
                        "scenario": attack,
                        "label": 1,
                    })
                    tx_id += 1
            elif attack == "takeover":
                rows.append({
                    "transaction_id": tx_id,
                    "user_id": user_id,
                    "archetype": arch,
                    "recipient_id": f"rec_atk_{u}",
                    "device_id": f"dev_hijack_{u}",
                    "timestamp_sec": round(start_ts, 1),
                    "amount": round(base_amt * float(rng.uniform(6.0, 14.0)), 2),
                    "product_cd": "C",
                    "card_network": "mastercard",
                    "card_type": "credit",
                    "device_type": "desktop",
                    "addr1_missing": True,
                    "scenario": attack,
                    "label": 1,
                })
                tx_id += 1
            else:
                # Odd hour (02:00 AM) + new recipient
                day_start = (start_ts // 86400) * 86400
                odd_ts = day_start + 2 * 3600 + float(rng.uniform(0, 1800))
                rows.append({
                    "transaction_id": tx_id,
                    "user_id": user_id,
                    "archetype": arch,
                    "recipient_id": f"rec_stranger_{u}",
                    "device_id": str(known_devs[0]),
                    "timestamp_sec": round(odd_ts, 1),
                    "amount": round(base_amt * float(rng.uniform(4.0, 9.0)), 2),
                    "product_cd": "C",
                    "card_network": "visa",
                    "card_type": "debit",
                    "device_type": "mobile",
                    "addr1_missing": True,
                    "scenario": attack,
                    "label": 1,
                })
                tx_id += 1

    df = pd.DataFrame(rows).sort_values(["timestamp_sec", "transaction_id"], kind="mergesort").reset_index(drop=True)
    return df


def build_demo_payloads() -> list[dict]:
    """5 concrete /v1/score payloads highlighting SecurePay's personalized risk behavior."""
    # Day 45 @ 14:00 (normal daytime) and 02:30 (odd hour)
    day_ts = 45 * 86400.0 + 14 * 3600.0
    night_ts = 45 * 86400.0 + 2.5 * 3600.0

    return [
        {
            "name": "1_cold_start_new_user",
            "payload": {
                "request_id": "demo-01-cold-start",
                "txn": {
                    "transaction_id": "demo-tx-1001",
                    "user_id": "syn_new_9999",
                    "recipient_id": "rec_shop_01",
                    "timestamp_sec": day_ts,
                    "amount": 600.0,
                    "currency": "INR",
                    "product_cd": "W",
                    "card_network": "visa",
                    "card_type": "debit",
                    "addr1_missing": False,
                    "device_type": "mobile",
                    "device_id": "dev_new_01",
                },
                "user_history_summary": {"prior_tx_count": 0},
            },
        },
        {
            "name": "2_merchant_routine_15000_inr",
            "payload": {
                "request_id": "demo-02-merchant-15k",
                "txn": {
                    "transaction_id": "demo-tx-1002",
                    "user_id": "syn_merchant_0012",
                    "recipient_id": "rec_supplier_03",
                    "timestamp_sec": day_ts,
                    "amount": 15000.0,
                    "currency": "INR",
                    "product_cd": "W",
                    "card_network": "visa",
                    "card_type": "debit",
                    "addr1_missing": False,
                    "device_type": "mobile",
                    "device_id": "dev_pos_01",
                },
                "user_history_summary": {
                    "prior_tx_count": 140,
                    "cnt_1h": 0,
                    "sum_1h": 0.0,
                    "cnt_24h": 2,
                    "sum_24h": 28000.0,
                    "cnt_7d": 14,
                    "sum_7d": 195000.0,
                    "cnt_30d": 58,
                    "sum_30d": 810000.0,
                    "prior_amt_mean": 14000.0,
                    "prior_amt_std": 4200.0,
                    "time_since_last_tx_sec": 18000.0,
                    "known_recipients": ["rec_supplier_03", "rec_supplier_01"],
                    "known_devices": ["dev_pos_01"],
                    "unique_recipients_30d": 6,
                    "unique_devices_30d": 1,
                },
            },
        },
        {
            "name": "3_student_anomalous_15000_inr",
            "payload": {
                "request_id": "demo-03-student-15k",
                "txn": {
                    "transaction_id": "demo-tx-1003",
                    "user_id": "syn_student_0007",
                    "recipient_id": "rec_stranger_88",
                    "timestamp_sec": night_ts,
                    "amount": 15000.0,
                    "currency": "INR",
                    "product_cd": "C",
                    "card_network": "visa",
                    "card_type": "credit",
                    "addr1_missing": True,
                    "device_type": "desktop",
                    "device_id": "dev_unknown_laptop",
                },
                "user_history_summary": {
                    "prior_tx_count": 48,
                    "cnt_1h": 3,
                    "sum_1h": 4500.0,
                    "cnt_24h": 4,
                    "sum_24h": 4900.0,
                    "cnt_7d": 7,
                    "sum_7d": 6100.0,
                    "cnt_30d": 22,
                    "sum_30d": 9800.0,
                    "prior_amt_mean": 420.0,
                    "prior_amt_std": 180.0,
                    "time_since_last_tx_sec": 75.0,
                    "known_recipients": ["rec_canteen", "rec_books"],
                    "known_devices": ["dev_phone_student"],
                    "unique_recipients_30d": 4,
                    "unique_devices_30d": 1,
                },
            },
        },
        {
            "name": "4_velocity_burst_attack",
            "payload": {
                "request_id": "demo-04-velocity-burst",
                "txn": {
                    "transaction_id": "demo-tx-1004",
                    "user_id": "syn_salaried_0042",
                    "recipient_id": "rec_mule_09",
                    "timestamp_sec": day_ts,
                    "amount": 4800.0,
                    "currency": "INR",
                    "product_cd": "C",
                    "card_network": "mastercard",
                    "card_type": "credit",
                    "addr1_missing": True,
                    "device_type": "desktop",
                    "device_id": "dev_emulator_02",
                },
                "user_history_summary": {
                    "prior_tx_count": 72,
                    "cnt_1h": 6,
                    "sum_1h": 19200.0,
                    "cnt_24h": 7,
                    "sum_24h": 21000.0,
                    "cnt_7d": 11,
                    "sum_7d": 27000.0,
                    "cnt_30d": 32,
                    "sum_30d": 64000.0,
                    "prior_amt_mean": 1950.0,
                    "prior_amt_std": 650.0,
                    "time_since_last_tx_sec": 42.0,
                    "known_recipients": ["rec_rent", "rec_utilities"],
                    "known_devices": ["dev_iphone_main"],
                    "unique_recipients_30d": 5,
                    "unique_devices_30d": 1,
                },
            },
        },
        {
            "name": "5_account_takeover_odd_hour",
            "payload": {
                "request_id": "demo-05-ato-odd-hour",
                "txn": {
                    "transaction_id": "demo-tx-1005",
                    "user_id": "syn_salaried_0105",
                    "recipient_id": "rec_offshore_77",
                    "timestamp_sec": night_ts,
                    "amount": 42000.0,
                    "currency": "INR",
                    "product_cd": "C",
                    "card_network": "visa",
                    "card_type": "credit",
                    "addr1_missing": True,
                    "device_type": "desktop",
                    "device_id": "dev_hijack_99",
                },
                "user_history_summary": {
                    "prior_tx_count": 90,
                    "cnt_1h": 0,
                    "sum_1h": 0.0,
                    "cnt_24h": 1,
                    "sum_24h": 1800.0,
                    "cnt_7d": 8,
                    "sum_7d": 17500.0,
                    "cnt_30d": 36,
                    "sum_30d": 79000.0,
                    "prior_amt_mean": 2200.0,
                    "prior_amt_std": 700.0,
                    "time_since_last_tx_sec": 36000.0,
                    "known_recipients": ["rec_grocery", "rec_isp"],
                    "known_devices": ["dev_android_user"],
                    "unique_recipients_30d": 7,
                    "unique_devices_30d": 1,
                },
            },
        },
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_events(n_users=400, days=90, seed=42)
    # Keep generated training data at the manifest's canonical source path so
    # a fresh clone can run `python -m ml.pipelines.train_all` immediately.
    csv_path = SOURCE_DIR / "synthetic_events.csv"
    df.to_csv(csv_path, index=False)

    demo = build_demo_payloads()
    demo_path = OUT_DIR / "demo_payloads.json"
    demo_path.write_text(json.dumps(demo, indent=2), encoding="utf-8")

    print(f"Saved {len(df):,} synthetic events -> {csv_path}")
    print(f"Fraud rate: {df['label'].mean():.4%} ({int(df['label'].sum())} frauds)")
    print("Scenario breakdown:", df["scenario"].value_counts().to_dict())
    print(f"Saved {len(demo)} demo payloads -> {demo_path}")


if __name__ == "__main__":
    main()
