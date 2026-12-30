"""Leakage-conscious, single-domain BankSim research benchmark.

Reads the verified CSV directly from archive.zip; it never extracts archives or
deserializes pickle data. Outputs only metrics/tables under results/.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from lightgbm import LGBMClassifier
except ImportError:  # sklearn HistGradientBoosting remains a supported fallback
    LGBMClassifier = None
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from ml.features import ALL_BEHAVIORAL_NUMERIC, TXN_ONLY_CATEGORICAL, TXN_ONLY_NUMERIC
from ml.features.behavioral import build_batch_features


ENTITY_AFFINITY = [
    "counterparty_prior_tx_count", "category_prior_tx_count",
    "customer_counterparty_prior_tx_count", "customer_category_prior_tx_count",
]
FEATURES = {
    "B": list(TXN_ONLY_NUMERIC),
    "C": list(TXN_ONLY_NUMERIC) + [f for f in ALL_BEHAVIORAL_NUMERIC[len(TXN_ONLY_NUMERIC):]
                                    if f not in ENTITY_AFFINITY],
    "C+": list(TXN_ONLY_NUMERIC) + list(ALL_BEHAVIORAL_NUMERIC[len(TXN_ONLY_NUMERIC):]),
}
CATEGORICAL = list(TXN_ONLY_CATEGORICAL)
SEED = 42


def load_banksim(archive: Path) -> pd.DataFrame:
    member = "bs140513_032310.csv"
    with zipfile.ZipFile(archive) as zf:
        with zf.open(member) as raw:
            df = pd.read_csv(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
    # BankSim step is the simulation day. Transaction order within a day is
    # intentionally not used as an ordering feature or state update sequence.
    out = pd.DataFrame({
        "transaction_id": [f"bs_{i:07d}" for i in range(len(df))],
        "user_id": df["customer"].astype(str),
        "recipient_id": df["merchant"].astype(str),
        "timestamp_sec": df["step"].astype("float64") * 86400.0,
        "amount": df["amount"].astype("float64"),
        "product_cd": df["category"].astype(str),
        "card_network": df["gender"].astype(str),
        "card_type": df["age"].astype(str),
        "device_type": df["zipcodeOri"].astype(str),
        "device_id": "__MISSING__",
        "category": df["category"].astype(str),
        "label": df["fraud"].astype("int8"),
        "domain": "banksim_mobile_money_sim",
        "currency": "SIM",
    })
    return out


def freeze_day_splits(df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    days = np.sort(df["timestamp_sec"].unique())
    if len(days) < 30:
        raise ValueError("Need at least 30 distinct days for the fixed chronological splits")
    # Fixed calendar-day counts by ordered day index: warm-up 8%, train 60%,
    # select 12%, calibration 8%, threshold 6%, test remainder.
    n = len(days)
    cuts = [max(1, round(n * x)) for x in (0.08, 0.68, 0.80, 0.88, 0.94)]
    cuts = sorted(cuts)
    names = ["warmup", "train", "select", "calibration", "threshold", "test"]
    bounds = [0, *cuts, n]
    splits = {}
    for name, lo, hi in zip(names, bounds[:-1], bounds[1:]):
        selected_days = days[lo:hi]
        splits[name] = df[df.timestamp_sec.isin(selected_days)].copy()
    meta = {
        name: {"day_count": int(splits[name].timestamp_sec.nunique()),
               "rows": int(len(splits[name])),
               "start_day_sec": float(splits[name].timestamp_sec.min()),
               "end_day_sec": float(splits[name].timestamp_sec.max()),
               "fraud_rate": float(splits[name].label.mean())}
        for name in names
    }
    ordered = [splits[nm] for nm in names]
    for left, right in zip(ordered, ordered[1:]):
        assert left.timestamp_sec.max() < right.timestamp_sec.min()
    return splits, meta


def preprocessors(features: list[str]):
    num = [c for c in features if c not in CATEGORICAL]
    cat = [c for c in CATEGORICAL if c in features]
    prep_tree = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], remainder="drop", verbose_feature_names_out=False)
    prep_linear = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], remainder="drop", verbose_feature_names_out=False)
    return num, cat, prep_tree, prep_linear


def factories(seed: int):
    specs = [
        ("M0_prior", "natural", "dummy", None),
        ("M1_logreg", "natural", "linear", LogisticRegression(max_iter=500, random_state=seed)),
        ("M1_logreg", "class_weight_balanced", "linear", LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)),
        ("M2_random_forest", "natural", "tree", RandomForestClassifier(n_estimators=80, max_depth=12, min_samples_leaf=40, n_jobs=-1, random_state=seed)),
        ("M2_random_forest", "class_weight_balanced", "tree", RandomForestClassifier(n_estimators=80, max_depth=12, min_samples_leaf=40, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
        ("M3_hist_gradient", "natural", "tree", HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=24, min_samples_leaf=80, l2_regularization=1.0, random_state=seed)),
        ("M3_hist_gradient", "sample_weight_balanced", "tree", HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=24, min_samples_leaf=80, l2_regularization=1.0, random_state=seed)),
    ]
    blockers = {}
    if LGBMClassifier is not None:
        specs.extend([
            ("M4_lightgbm", "natural", "tree", LGBMClassifier(n_estimators=220, learning_rate=0.04, num_leaves=24, min_child_samples=100, reg_lambda=2, n_jobs=-1, verbosity=-1, random_state=seed)),
            ("M4_lightgbm", "class_weight_balanced", "tree", LGBMClassifier(n_estimators=220, learning_rate=0.04, num_leaves=24, min_child_samples=100, reg_lambda=2, class_weight="balanced", n_jobs=-1, verbosity=-1, random_state=seed)),
        ])
    else:
        blockers["M4_lightgbm"] = "not run: lightgbm is not installed; M3 HistGradientBoosting is the sklearn fallback"
    blockers.update({"M5_xgboost": "not run: xgboost is not installed; HistGradientBoosting is the sklearn fallback",
                     "M6_neural": "not run: torch/tensorflow are not installed; no neural result claimed",
                     "M7_sequence": "not run: sequence package/data requirements are unavailable; no sequence result claimed"})
    return specs, blockers


def raw_scores(model, X, prior: float | None = None):
    if model is None:
        return np.full(len(X), 0.5 if prior is None else prior, dtype=float)
    return model.predict_proba(X)[:, 1]


def metrics(y: np.ndarray, p: np.ndarray, threshold: float, amounts: np.ndarray) -> dict:
    pred = p >= threshold
    tp = int(np.sum((y == 1) & pred)); fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred)); tn = int(np.sum((y == 0) & ~pred))
    return {
        "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)), "alerts_per_1k": float(pred.mean() * 1000),
        "missed_fraud_amount": float(amounts[(y == 1) & ~pred].sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-8, 1 - 1e-8), labels=[0, 1])),
    }


def calibrators(raw_fit, y_fit, raw_check, y_check):
    sigmoid = LogisticRegression(max_iter=500).fit(raw_fit.reshape(-1, 1), y_fit)
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_fit, y_fit)
    p_sig = sigmoid.predict_proba(raw_check.reshape(-1, 1))[:, 1]
    p_iso = iso.predict(raw_check)
    choices = {"sigmoid": (sigmoid, p_sig), "isotonic": (iso, p_iso)}
    score = {k: {"brier": float(brier_score_loss(y_check, v[1])),
                 "log_loss": float(log_loss(y_check, np.clip(v[1], 1e-8, 1 - 1e-8), labels=[0, 1]))}
             for k, v in choices.items()}
    best = min(choices, key=lambda k: (score[k]["brier"], score[k]["log_loss"]))
    return best, choices[best][0], score


def apply_cal(method, cal, values):
    return cal.predict_proba(values.reshape(-1, 1))[:, 1] if method == "sigmoid" else cal.predict(values)


def latency_ms(model, X, n=1000):
    if model == "dummy": return [0.0, 0.0, 0.0]
    samples = X[:min(n, len(X))]
    values = []
    for i in range(len(samples)):
        start = time.perf_counter_ns(); model.predict_proba(samples[i:i+1]); values.append((time.perf_counter_ns()-start)/1e6)
    return [float(np.percentile(values, q)) for q in (50, 95, 99)]


def run(archive: Path, output_dir: Path, seed: int) -> dict:
    events = load_banksim(archive)
    features = build_batch_features(events)
    # Freeze day split boundaries before fitting any estimator.
    splits, split_meta = freeze_day_splits(features)
    specs, blockers = factories(seed)
    y_train = splits["train"].label.to_numpy(dtype=np.int8)
    results = []
    selections = {}
    for feature_set, names in FEATURES.items():
        print(f"[research] {feature_set}: {len(names)} numeric features + {len(CATEGORICAL)} categorical")
        num, cat, prep_tree, prep_linear = preprocessors(names + CATEGORICAL)
        # fit preprocessing only on train. Keep one representation for all models.
        prep = prep_linear
        X_train = prep.fit_transform(splits["train"])
        X_select = prep.transform(splits["select"])
        X_cal = prep.transform(splits["calibration"])
        X_thr = prep.transform(splits["threshold"])
        X_test = prep.transform(splits["test"])
        candidate_rows = []
        fitted = {}
        for model_name, imbalance, prep_kind, model in specs:
            if model is None:
                p = np.full(len(splits["select"]), float(y_train.mean()))
            else:
                # Class weighting affects fit only; no resampling or validation/test balancing.
                model.fit(X_train, y_train, sample_weight=(
                    np.where(y_train == 1, (len(y_train)-y_train.sum())/max(y_train.sum(), 1), 1.0)
                    if imbalance == "sample_weight_balanced" else None
                ))
                p = raw_scores(model, X_select)
            pr = float(average_precision_score(splits["select"].label, p))
            candidate_rows.append({"model": model_name, "imbalance_treatment": imbalance, "selection_pr_auc": pr})
            fitted[(model_name, imbalance)] = model
        winner = max(candidate_rows, key=lambda r: (r["selection_pr_auc"], r["model"], r["imbalance_treatment"]))
        key = (winner["model"], winner["imbalance_treatment"])
        model = fitted[key]
        selections[feature_set] = {"winner": winner, "candidates": candidate_rows}
        prior = float(y_train.mean())
        raw_cal = raw_scores(model, X_cal, prior)
        raw_thr = raw_scores(model, X_thr, prior)
        raw_test = raw_scores(model, X_test, prior)
        cal_fit_n = max(1, len(raw_cal) // 2)
        method, calibrator, cal_quality = calibrators(
            raw_cal[:cal_fit_n], splits["calibration"].label.to_numpy()[:cal_fit_n],
            raw_cal[cal_fit_n:], splits["calibration"].label.to_numpy()[cal_fit_n:])
        # Method selection was made on the held-out half of calibration. Refit
        # that fixed method on the full calibration partition before thresholding.
        y_cal = splits["calibration"].label.to_numpy(dtype=np.int8)
        if method == "sigmoid":
            calibrator = LogisticRegression(max_iter=500).fit(raw_cal.reshape(-1, 1), y_cal)
        else:
            calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw_cal, y_cal)
        p_thr = apply_cal(method, calibrator, raw_thr)
        y_thr = splits["threshold"].label.to_numpy(dtype=np.int8)
        thresholds = np.unique(np.r_[0.0, p_thr, 1.0])
        f1s = [f1_score(y_thr, p_thr >= t, zero_division=0) for t in thresholds]
        threshold = float(thresholds[int(np.argmax(f1s))])
        p_test = apply_cal(method, calibrator, raw_test)
        y_test = splits["test"].label.to_numpy(dtype=np.int8)
        test_metrics = metrics(y_test, p_test, threshold, splits["test"].tx_amount.to_numpy())
        p50, p95, p99 = latency_ms(model, X_test)
        test_with_history = splits["test"].copy()
        cold_rows = {}
        buckets = [("0", test_with_history.user_prior_tx_count == 0),
                   ("1-2", test_with_history.user_prior_tx_count.between(1, 2)),
                   ("3-9", test_with_history.user_prior_tx_count.between(3, 9)),
                   ("10+", test_with_history.user_prior_tx_count >= 10)]
        for label, mask in buckets:
            cold_rows[label] = {"rows": int(mask.sum()), "fraud": int(test_with_history.loc[mask, "label"].sum()),
                                "recall": (float(recall_score(test_with_history.loc[mask, "label"], p_test[mask.to_numpy()] >= threshold, zero_division=0))
                                           if mask.sum() and test_with_history.loc[mask, "label"].sum() else None)}
        results.append({
            "dataset": "BankSim", "split": "warmup/train/select/calibration/threshold/test by frozen step-day boundaries",
            "seed": seed, "model": winner["model"], "feature_set": feature_set,
            "imbalance_treatment": winner["imbalance_treatment"], "calibration": method,
            "threshold": threshold, "threshold_selection_f1": float(max(f1s)),
            "PR-AUC": test_metrics["pr_auc"], "ROC-AUC": test_metrics["roc_auc"],
            "F1": test_metrics["f1"], "precision": test_metrics["precision"],
            "recall": test_metrics["recall"], "FPR": test_metrics["fpr"],
            "alerts_per_1k": test_metrics["alerts_per_1k"],
            "missed_fraud_amount": test_metrics["missed_fraud_amount"],
            "p50_latency_ms": p50, "p95_latency_ms": p95, "p99_latency_ms": p99,
            "cold_start_slices": cold_rows,
            "calibration_quality_holdout": cal_quality,
            "test_confusion": {k: test_metrics[k] for k in ("tp", "fp", "fn", "tn")},
        })
        print(f"[research] {feature_set} winner={winner['model']}/{winner['imbalance_treatment']} "
              f"PR-AUC={test_metrics['pr_auc']:.4f} threshold={threshold:.6g}")

    by = {r["feature_set"]: r for r in results}
    is_paired = (by["C"]["model"], by["C"]["imbalance_treatment"]) == (
        by["B"]["model"], by["B"]["imbalance_treatment"])
    deltas = ({metric: float(by["C"][metric] - by["B"][metric])
               for metric in ("PR-AUC", "ROC-AUC", "F1", "precision", "recall", "FPR",
                              "alerts_per_1k", "missed_fraud_amount", "threshold",
                              "threshold_selection_f1", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms")}
              if is_paired else None)
    report = {
        "dataset": "BankSim transaction export from archive.zip; separate from IEEE-CIS and synthetic INR",
        "splits": split_meta, "models": selections, "feature_set_test_results": results,
        "paired_C_minus_B_test_deltas": deltas,
        "C_minus_B_pairing_note": ("same selected model family, imbalance treatment, seed and test rows"
                                   if is_paired else "not paired: selected model/treatment differs"),
        "handbook_per_scenario_recall": "unavailable: only untrusted pickle archive supplied; not deserialized",
        "candidate_blockers": blockers,
        "synthetic_inr_quarantine": {
            "run_id": "synthetic_inr_20261229T165113Z", "status": "QUARANTINED_FOR_PERFORMANCE_CLAIMS",
            "evidence": "prior registry reports perfect ranking and 0.0001 thresholds; generator scenario labels are structurally separable; do not cite as generalizable performance or use as benchmark winner",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "research_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    leaderboard = pd.DataFrame(results)
    leaderboard["cold_start_slices"] = leaderboard["cold_start_slices"].map(
        lambda value: json.dumps(value, sort_keys=True, separators=(",", ":")))
    leaderboard = leaderboard.drop(columns=["calibration_quality_holdout", "test_confusion"])
    if deltas is not None:
        paired = {key: "" for key in leaderboard.columns}
        paired.update({"dataset": "BankSim", "split": "same frozen test rows; paired C minus B",
                       "seed": seed, "model": "C_minus_B_delta", "feature_set": "C-B",
                       "imbalance_treatment": by["C"]["imbalance_treatment"],
                       "calibration": "per-arm calibration", "threshold": "per-arm threshold"})
        paired.update(deltas)
        paired["cold_start_slices"] = "see report: results are per arm, not subtracted"
        leaderboard = pd.concat([leaderboard, pd.DataFrame([paired])], ignore_index=True)
    leaderboard.to_csv(output_dir / "leaderboard.csv", index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banksim-zip", type=Path, default=Path("archive.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    report = run(args.banksim_zip, args.output_dir, args.seed)
    print(json.dumps({"leaderboard": str(args.output_dir / "leaderboard.csv"),
                      "report": str(args.output_dir / "research_report.json"),
                      "results": report["feature_set_test_results"]}, indent=2))


if __name__ == "__main__":
    main()
