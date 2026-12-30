"""Train/select-only BankSim tuning with frozen temporal splits and test-once reporting."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from ml.features import ALL_BEHAVIORAL_NUMERIC, TXN_ONLY_CATEGORICAL, TXN_ONLY_NUMERIC
from ml.pipelines.research import LGBMClassifier, freeze_day_splits, load_banksim
from ml.features.behavioral import build_batch_features

SEED = 42
ENTITY_AFFINITY = {"counterparty_prior_tx_count", "category_prior_tx_count",
                   "customer_counterparty_prior_tx_count", "customer_category_prior_tx_count"}
C_NUMERIC = list(dict.fromkeys([name for name in ALL_BEHAVIORAL_NUMERIC if name not in ENTITY_AFFINITY] + [
    "cnt_1d", "sum_1d", "rolling_7d_amount_median", "rolling_30d_amount_median",
    "rolling_7d_amount_mad", "rolling_30d_amount_mad", "robust_amount_zscore_7d",
    "robust_amount_zscore_30d", "amount_ratio_to_7d_max", "amount_ratio_to_30d_max",
    "cnt_1d_to_7d", "sum_1d_to_7d", "distinct_counterparties_7d",
    "distinct_counterparties_30d", "repeat_counterparty_gap_sec", "amount_ratio_x_is_new_merchant",
    "category_train_frequency",
]))


def _frequency_encode(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    counts = splits["train"].category.fillna("__MISSING__").astype(str).value_counts()
    denom = max(int(counts.sum()), 1)
    enc = (counts / denom).to_dict()
    default = 1.0 / denom
    for frame in splits.values():
        frame["category_train_frequency"] = frame.category.fillna("__MISSING__").astype(str).map(enc).fillna(default).astype(float)
    return {"counts": {str(k): int(v) for k, v in counts.items()}, "denominator": denom,
            "unseen_default": default, "mapping": {str(k): float(v) for k, v in enc.items()}}


def _preprocess(train: pd.DataFrame, others: list[pd.DataFrame], numeric: list[str]):
    categorical = [c for c in TXN_ONLY_CATEGORICAL if c in train.columns]
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], remainder="drop", verbose_feature_names_out=False)
    X_train = prep.fit_transform(train)
    return prep, X_train, [prep.transform(frame) for frame in others]


def _trial_configs(family: str, trial_count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + sum(map(ord, family)))
    trials = []
    for i in range(trial_count):
        pos_weight = rng.choice([1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0])
        natural = pos_weight == 1.0
        if family == "lightgbm":
            params = {"n_estimators": rng.choice([100, 150, 220, 300]),
                      "learning_rate": rng.choice([0.025, 0.04, 0.06, 0.09]),
                      "num_leaves": rng.choice([7, 15, 23, 31]),
                      "min_child_samples": rng.choice([35, 60, 100, 160]),
                      "reg_lambda": rng.choice([0.5, 1.0, 2.0, 5.0, 10.0]),
                      "max_bin": rng.choice([63, 127, 255]), "n_jobs": -1,
                      "verbosity": -1, "random_state": seed + i}
            params["scale_pos_weight"] = pos_weight
        elif family == "hist_gradient_boosting":
            params = {"max_iter": rng.choice([60, 90, 120, 160]),
                      "learning_rate": rng.choice([0.025, 0.04, 0.06, 0.09]),
                      "max_leaf_nodes": rng.choice([7, 15, 23, 31]),
                      "min_samples_leaf": rng.choice([30, 60, 100, 160]),
                      "l2_regularization": rng.choice([0.1, 1.0, 3.0, 10.0]),
                      "scale_pos_weight": pos_weight,
                      "random_state": seed + i}
        elif family == "random_forest":
            params = {"n_estimators": rng.choice([48, 72, 100, 140]),
                      "max_depth": rng.choice([8, 12, 18, None]),
                      "min_samples_leaf": rng.choice([8, 16, 32, 60]),
                      "max_features": rng.choice(["sqrt", 0.6, 0.85]),
                      "scale_pos_weight": pos_weight,
                      "n_jobs": -1, "random_state": seed + i}
        elif family == "xgboost":
            params = {"n_estimators": rng.choice([100, 180, 260]), "max_depth": rng.choice([3, 5, 7]),
                      "learning_rate": rng.choice([0.03, 0.05, 0.08]), "subsample": 0.85,
                      "colsample_bytree": 0.85, "reg_lambda": rng.choice([1, 3, 8]),
                      "scale_pos_weight": pos_weight, "n_jobs": -1, "eval_metric": "aucpr",
                      "random_state": seed + i}
        elif family == "catboost":
            params = {"iterations": rng.choice([120, 200, 300]), "depth": rng.choice([4, 6, 8]),
                      "learning_rate": rng.choice([0.03, 0.05, 0.08]), "l2_leaf_reg": rng.choice([1, 3, 8]),
                      "verbose": False, "random_seed": seed + i,
                      "scale_pos_weight": pos_weight}
        else:
            raise ValueError(f"Unknown model family: {family}")
        trials.append({"trial": i + 1, "params": params,
                       "imbalance_treatment": "natural_prevalence" if natural else f"positive_weight_{pos_weight:g}",
                       "scale_pos_weight": pos_weight})
    return trials


def _build(family: str, params: dict[str, Any]):
    if family == "lightgbm":
        model = LGBMClassifier(**params)
        return model, None
    if family == "hist_gradient_boosting":
        params = dict(params); factor = params.pop("scale_pos_weight", 1.0)
        return HistGradientBoostingClassifier(**params), factor
    if family == "random_forest":
        params = dict(params); factor = params.pop("scale_pos_weight", 1.0)
        return RandomForestClassifier(**params), factor
    if family == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**params), None
    if family == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**params), None
    raise ValueError(family)


def _weights_for(y: np.ndarray, factor: float | None) -> np.ndarray | None:
    if factor is None or factor == 1:
        return None
    weights = np.ones(len(y), dtype=float)
    weights[y == 1] = factor
    return weights


def _fit(model, family: str, X: np.ndarray, y: np.ndarray, factor: float | None) -> None:
    weights = _weights_for(y, factor)
    if family in {"hist_gradient_boosting", "random_forest"} and weights is not None:
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)


def _prob(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def _quick_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = p >= 0.5
    fp = int(np.sum((y == 0) & pred)); tn = int(np.sum((y == 0) & ~pred))
    return {"PR-AUC": float(average_precision_score(y, p)),
            "ROC-AUC": float(roc_auc_score(y, p)),
            "F1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(np.sum((y == 1) & pred) / max(int(pred.sum()), 1)),
            "recall": float(np.sum((y == 1) & pred) / max(int(np.sum(y == 1)), 1)),
            "FPR": float(fp / max(fp + tn, 1)),
            "Brier": float(brier_score_loss(y, p))}


def _calibrate(raw_cal: np.ndarray, y_cal: np.ndarray, seed: int):
    half = max(1, len(y_cal) // 2)
    fit_ix, check_ix = np.arange(half), np.arange(half, len(y_cal))
    candidates = {}
    quality = {}
    try:
        candidates["sigmoid"] = LogisticRegression(max_iter=500, random_state=seed).fit(raw_cal[fit_ix, None], y_cal[fit_ix])
        candidates["isotonic"] = IsotonicRegression(out_of_bounds="clip").fit(raw_cal[fit_ix], y_cal[fit_ix])
        for name, cal in candidates.items():
            probs = cal.predict_proba(raw_cal[check_ix, None])[:, 1] if name == "sigmoid" else cal.predict(raw_cal[check_ix])
            quality[name] = {"brier": float(brier_score_loss(y_cal[check_ix], probs)),
                             "log_loss": float(log_loss(y_cal[check_ix], np.clip(probs, 1e-8, 1 - 1e-8), labels=[0, 1]))}
        method = min(quality, key=lambda k: (quality[k]["brier"], quality[k]["log_loss"]))
        final = (LogisticRegression(max_iter=500, random_state=seed).fit(raw_cal[:, None], y_cal)
                 if method == "sigmoid" else IsotonicRegression(out_of_bounds="clip").fit(raw_cal, y_cal))
        return method, final, quality
    except (ValueError, FloatingPointError) as exc:
        return "riskIndex", None, {"riskIndex_fallback": {"reason": str(exc)}}


def _apply_cal(method: str, cal: Any, raw: np.ndarray) -> np.ndarray:
    if method == "sigmoid": return cal.predict_proba(raw.reshape(-1, 1))[:, 1]
    if method == "isotonic": return cal.predict(raw)
    return np.clip(raw, 0.0, 1.0)


def _thresholds(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.r_[0.0, p, 1.0])
    f1_threshold = max(candidates, key=lambda t: (f1_score(y, p >= t, zero_division=0), t))
    valid = []
    for threshold in candidates:
        pred = p >= threshold
        fpr = np.sum((y == 0) & pred) / max(int(np.sum(y == 0)), 1)
        recall = np.sum((y == 1) & pred) / max(int(np.sum(y == 1)), 1)
        if fpr <= 0.002:
            valid.append((recall, threshold))
    fpr_threshold = max(valid, default=(0.0, 1.0), key=lambda x: (x[0], x[1]))[1]
    return float(f1_threshold), float(fpr_threshold)


def _operating_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    base = _quick_metrics(y, p)
    pred = p >= threshold
    base.update({"F1": float(f1_score(y, pred, zero_division=0)),
                 "precision": float(np.sum((y == 1) & pred) / max(int(pred.sum()), 1)),
                 "recall": float(np.sum((y == 1) & pred) / max(int(np.sum(y == 1)), 1)),
                 "FPR": float(np.sum((y == 0) & pred) / max(int(np.sum(y == 0)), 1)),
                 "alerts_per_1k": float(pred.mean() * 1000)})
    return base


def _latency(model, X: np.ndarray, n: int = 1000) -> list[float]:
    times = []
    for i in range(min(len(X), n)):
        start = time.perf_counter_ns(); model.predict_proba(X[i:i + 1]); times.append((time.perf_counter_ns() - start) / 1e6)
    return [float(np.percentile(times, q)) for q in (50, 95, 99)]


def run(archive: Path, output_dir: Path, artifact_root: Path, seed: int = SEED,
        trials_per_family: int = 25, fit_sample_rows: int = 160_000) -> dict[str, Any]:
    if not 25 <= trials_per_family <= 40:
        raise ValueError("Use 25-40 trials per family")
    events = load_banksim(archive)
    replayed = build_batch_features(events)
    splits, split_meta = freeze_day_splits(replayed)
    frequency = _frequency_encode(splits)  # mapping is derived from train only
    numeric = list(C_NUMERIC)
    numeric = [c for c in numeric if c in splits["train"].columns]
    train_frame = splits["train"]
    y_train_all = train_frame.label.to_numpy(dtype=np.int8)
    if fit_sample_rows < len(train_frame):
        fit_idx, _ = train_test_split(np.arange(len(train_frame)), train_size=fit_sample_rows,
                                      stratify=y_train_all, random_state=seed)
    else:
        fit_idx = np.arange(len(train_frame))
    tune_train = train_frame.iloc[fit_idx]
    y_tune = tune_train.label.to_numpy(dtype=np.int8)
    preprocessor, X_fit, [X_select, X_cal, X_threshold, X_test] = _preprocess(
        tune_train, [splits[n] for n in ("select", "calibration", "threshold", "test")], numeric)
    y_select = splits["select"].label.to_numpy(dtype=np.int8)
    trial_rows: list[dict[str, Any]] = []
    family_winners: dict[str, dict[str, Any]] = {}
    families = ["lightgbm", "hist_gradient_boosting", "random_forest"]
    blockers = {}
    try:
        import xgboost  # noqa: F401
        families.append("xgboost")
    except ImportError:
        blockers["xgboost"] = "not installed; not run"
    try:
        import catboost  # noqa: F401
        families.append("catboost")
    except ImportError:
        blockers["catboost"] = "not installed; not run"
    if LGBMClassifier is None:
        families.remove("lightgbm")
        blockers["lightgbm"] = "not installed; sklearn HistGradientBoosting used"

    for family in families:
        print(f"[banksim-push] tuning {family}: {trials_per_family} trials", flush=True)
        trials = _trial_configs(family, trials_per_family, seed)
        scored = []
        for trial in trials:
            model, factor = _build(family, trial["params"])
            _fit(model, family, X_fit, y_tune, factor)
            p_select = _prob(model, X_select)
            metrics = _quick_metrics(y_select, p_select)
            # Small select-only timing sample per tuning trial; final candidate
            # latency is measured on the untouched test rows once below.
            latency = _latency(model, X_select, n=100)
            row = {"dataset": "BankSim", "split": "select (trial selection; train-only fit)", "seed": seed,
                   "model": family, "trial": trial["trial"], "feature_set": "C_past_only_plus_train_frequency",
                   "imbalance_treatment": trial["imbalance_treatment"], "calibration": "none; selection only",
                   "threshold": 0.5, **metrics, "p50_latency_ms": latency[0], "p95_latency_ms": latency[1],
                   "p99_latency_ms": latency[2], "parameters": trial["params"]}
            trial_rows.append(row)
            select_f1 = float(f1_score(y_select, p_select >= 0.5, zero_division=0))
            scored.append((metrics["PR-AUC"], select_f1, trial, model, factor, p_select))
            if trial["trial"] % 5 == 0:
                print(f"[banksim-push] {family} trial {trial['trial']}/{trials_per_family} select_PR_AUC={metrics['PR-AUC']:.5f}", flush=True)
        best_pr = max(scored, key=lambda x: x[0])
        best_f1 = max(scored, key=lambda x: x[1])
        # Final model for this family is refit on the full frozen train split.
        best_params = best_f1[2]["params"]
        final_model, final_factor = _build(family, best_params)
        _fit(final_model, family, preprocessor.transform(train_frame), y_train_all, final_factor)
        family_winners[family] = {"model": final_model, "factor": final_factor, "params": best_params,
                                  "trial": best_f1[2]["trial"], "select_pr_auc": best_f1[0],
                                  "max_pr_trial": best_pr[2]["trial"], "max_pr_select_pr_auc": best_pr[0],
                                  "select_f1_at_0_5": best_f1[1], "f1_trial": best_f1[2]["trial"],
                                  "f1_trial_select_f1": best_f1[1], "p_select": best[5]}

    # Train-only fitted baseline included in the same select-side trial table.
    if "lightgbm" in family_winners:
        baseline_params = {"n_estimators": 220, "learning_rate": 0.04, "num_leaves": 24,
                           "min_child_samples": 100, "reg_lambda": 2, "n_jobs": -1,
                           "verbosity": -1, "random_state": seed, "scale_pos_weight": 1.0}
        baseline, _ = _build("lightgbm", baseline_params)
        _fit(baseline, "lightgbm", X_fit, y_tune, None)
        pb = _prob(baseline, X_select); mb = _quick_metrics(y_select, pb); lb = _latency(baseline, X_select, n=100)
        trial_rows.append({"dataset": "BankSim", "split": "select (baseline; train-only fit)", "seed": seed,
                           "model": "lightgbm_default_baseline", "trial": 0,
                           "feature_set": "C_past_only_plus_train_frequency", "imbalance_treatment": "natural_prevalence",
                           "calibration": "none; selection only", "threshold": 0.5, **mb,
                           "p50_latency_ms": lb[0], "p95_latency_ms": lb[1], "p99_latency_ms": lb[2],
                           "parameters": baseline_params})
    prior_p = np.full(len(y_select), float(y_tune.mean()))
    prior_metrics = _quick_metrics(y_select, prior_p)
    trial_rows.append({"dataset": "BankSim", "split": "select (prior baseline; train prevalence only)",
                       "seed": seed, "model": "M0_prior", "trial": 0,
                       "feature_set": "transaction-only prevalence baseline", "imbalance_treatment": "natural_prevalence",
                       "calibration": "none", "threshold": 0.5, **prior_metrics,
                       "p50_latency_ms": 0.0, "p95_latency_ms": 0.0, "p99_latency_ms": 0.0,
                       "parameters": {"training_prevalence": float(y_tune.mean())}})

    # Recheck the prior raw merchant/category-count ablation using the current
    # richer C feature set. It is reported on select only and never touches test.
    best_family_name = max(family_winners, key=lambda name: family_winners[name]["select_pr_auc"])
    best_family = family_winners[best_family_name]
    c_plus_numeric = list(dict.fromkeys(numeric + sorted(ENTITY_AFFINITY)))
    plus_prep, plus_fit, [plus_select] = _preprocess(tune_train, [splits["select"]], c_plus_numeric)
    plus_model, plus_factor = _build(best_family_name, best_family["params"])
    _fit(plus_model, best_family_name, plus_fit, y_tune, plus_factor)
    plus_select_probs = _prob(plus_model, plus_select)
    plus_metrics = _quick_metrics(y_select, plus_select_probs)
    plus_latency = _latency(plus_model, plus_select)
    trial_rows.append({"dataset": "BankSim", "split": "select (C+ ablation only; not considered for test selection)",
                       "seed": seed, "model": best_family_name, "trial": "C+_ablation",
                       "feature_set": "C+_merchant_category_volume", "imbalance_treatment": "same as C winner",
                       "calibration": "none; selection only", "threshold": 0.5, **plus_metrics,
                       "p50_latency_ms": plus_latency[0], "p95_latency_ms": plus_latency[1],
                       "p99_latency_ms": plus_latency[2], "parameters": best_family["params"]})
    ablation = {"feature_set": "C+_merchant_category_volume", "select_PR_AUC": plus_metrics["PR-AUC"],
                "best_C_select_PR_AUC": best_family["select_pr_auc"],
                "retained_in_deployment_features": False,
                "select_delta_Cplus_minus_C": plus_metrics["PR-AUC"] - best_family["select_pr_auc"],
                "reason": "C+ is a select-only ablation; raw merchant/category volume remains excluded from the deployed C arm"}

    # Soft voting over one tuned winner per family. Weights are selected only
    # from select predictions using a deterministic simplex grid.
    names = list(family_winners)
    select_probs = {name: family_winners[name]["p_select"] for name in names}
    ensemble_weights = None
    ensemble_names = names[:min(3, len(names))]
    best_ensemble_pr = -1.0
    weight_grid = [i / 10 for i in range(11)]
    if len(ensemble_names) == 3:
        weight_candidates = [(a, b, 1-a-b) for a in weight_grid for b in weight_grid if a+b <= 1]
    elif len(ensemble_names) == 2:
        weight_candidates = [(a, 1-a) for a in weight_grid]
    else:
        weight_candidates = [(1.0,)]
    for weights in weight_candidates:
        if any(w < 0 for w in weights): continue
        p = sum(w * select_probs[n] for n, w in zip(ensemble_names, weights))
        score = average_precision_score(y_select, p)
        if score > best_ensemble_pr:
            best_ensemble_pr, ensemble_weights = float(score), list(weights)

    # Candidate final reporting on the frozen calibration, threshold and test splits.
    final_rows = []
    calibrated_bundles = {}
    for name, winner in family_winners.items():
        model = winner["model"]
        raw_cal = _prob(model, preprocessor.transform(splits["calibration"]))
        y_cal = splits["calibration"].label.to_numpy(dtype=np.int8)
        method, cal, cal_quality = _calibrate(raw_cal, y_cal, seed)
        p_threshold = _apply_cal(method, cal, _prob(model, preprocessor.transform(splits["threshold"])))
        y_threshold = splits["threshold"].label.to_numpy(dtype=np.int8)
        threshold_f1, threshold_fpr = _thresholds(y_threshold, p_threshold)
        p_test = _apply_cal(method, cal, _prob(model, X_test))
        y_test = splits["test"].label.to_numpy(dtype=np.int8)
        lat = _latency(model, X_test)
        for operating_name, threshold in (("F1_max_threshold", threshold_f1), ("FPR_le_0.002_threshold", threshold_fpr)):
            mm = _operating_metrics(y_test, p_test, threshold)
            factor = winner["params"].get("scale_pos_weight", winner["factor"])
            treatment = "natural_prevalence" if factor is None or factor == 1 else f"positive_weight_{factor:g}"
            final_rows.append({"dataset": "BankSim", "split": "untouched test; selected once after train/select/calibration/threshold",
                               "seed": seed, "model": name, "trial": winner["trial"],
                               "feature_set": "C_past_only_plus_train_frequency", "imbalance_treatment": treatment, "calibration": method,
                               "operating_point": operating_name, "threshold": threshold,
                               "threshold_split_f1": float(f1_score(y_threshold, p_threshold >= threshold_f1, zero_division=0)) if operating_name == "F1_max_threshold" else None,
                               "threshold_split_fpr": float(np.sum((y_threshold == 0) & (p_threshold >= threshold)) / max(np.sum(y_threshold == 0), 1)),
                               "calibration_quality": cal_quality, **mm,
                               "p50_latency_ms": lat[0], "p95_latency_ms": lat[1], "p99_latency_ms": lat[2]})
        calibrated_bundles[name] = {"model": model, "calibration_method": method, "calibrator": cal,
                                    "thresholds": {"f1": threshold_f1, "fpr_0_002": threshold_fpr}}

    # Ensemble calibrated from weighted model raw scores. Select-only weights.
    def ensemble_raw(frame: pd.DataFrame) -> np.ndarray:
        X = preprocessor.transform(frame)
        return sum(w * _prob(family_winners[n]["model"], X) for n, w in zip(ensemble_names, ensemble_weights))

    raw_cal_ens = ensemble_raw(splits["calibration"])
    y_cal = splits["calibration"].label.to_numpy(dtype=np.int8)
    ens_method, ens_cal, ens_quality = _calibrate(raw_cal_ens, y_cal, seed)
    raw_threshold_ens = ensemble_raw(splits["threshold"])
    y_threshold = splits["threshold"].label.to_numpy(dtype=np.int8)
    p_threshold_ens = _apply_cal(ens_method, ens_cal, raw_threshold_ens)
    ens_t_f1, ens_t_fpr = _thresholds(y_threshold, p_threshold_ens)
    p_test_ens = _apply_cal(ens_method, ens_cal, ensemble_raw(splits["test"]))
    y_test = splits["test"].label.to_numpy(dtype=np.int8)
    ensemble_latency_values = []
    X_ensemble_test = X_test[:min(1000, len(X_test))]
    for i in range(len(X_ensemble_test)):
        start = time.perf_counter_ns()
        raw_i = sum(w * _prob(family_winners[n]["model"], X_ensemble_test[i:i + 1])
                    for n, w in zip(ensemble_names, ensemble_weights))
        _apply_cal(ens_method, ens_cal, raw_i)
        ensemble_latency_values.append((time.perf_counter_ns() - start) / 1e6)
    ensemble_latency = [float(np.percentile(ensemble_latency_values, q)) for q in (50, 95, 99)]
    for operating_name, threshold in (("F1_max_threshold", ens_t_f1), ("FPR_le_0.002_threshold", ens_t_fpr)):
        mm = _operating_metrics(y_test, p_test_ens, threshold)
        final_rows.append({"dataset": "BankSim", "split": "untouched test; ensemble weights selected on select only",
                           "seed": seed, "model": "soft_voting_ensemble", "trial": "select_weight_grid",
                           "feature_set": "C_past_only_plus_train_frequency", "imbalance_treatment": "mixed; per-member params",
                           "calibration": ens_method, "operating_point": operating_name, "threshold": threshold,
                           "threshold_split_f1": float(f1_score(y_threshold, p_threshold_ens >= ens_t_f1, zero_division=0)) if operating_name == "F1_max_threshold" else None,
                           "threshold_split_fpr": float(np.sum((y_threshold == 0) & (p_threshold_ens >= threshold)) / max(np.sum(y_threshold == 0), 1)),
                           "calibration_quality": ens_quality, **mm,
                           "p50_latency_ms": ensemble_latency[0], "p95_latency_ms": ensemble_latency[1], "p99_latency_ms": ensemble_latency[2]})

    # Rows for every tuning trial report select-only metrics. Only the selected
    # per-family candidates and ensemble receive untouched test metrics above.
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_frame = pd.DataFrame(trial_rows)
    final_frame = pd.DataFrame(final_rows)
    for frame in (trial_frame, final_frame):
        for col in ("parameters", "calibration_quality"):
            if col in frame:
                frame[col] = frame[col].map(lambda x: json.dumps(x, sort_keys=True) if isinstance(x, dict) else x)
    leaderboard = pd.concat([trial_frame, final_frame], ignore_index=True, sort=False)
    leaderboard.to_csv(output_dir / "leaderboard.csv", index=False)

    winner_name = max(family_winners, key=lambda name: family_winners[name]["select_f1_at_0_5"])
    # Pick deployment artifact using select PR-AUC among tuned individuals and
    # the select-weighted ensemble; never consult test metrics for this choice.
    ensemble_select_pr = float(best_ensemble_pr)
    best_individual_f1 = family_winners[winner_name]["select_f1_at_0_5"]
    ensemble_select_f1 = float(f1_score(y_select, sum(w * select_probs[n] for n, w in zip(ensemble_names, ensemble_weights)) >= 0.5, zero_division=0))
    deploy_ensemble = ensemble_select_f1 > best_individual_f1
    final_model_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = artifact_root / f"banksim_{final_model_id}"
    artifact_dir.mkdir(parents=True, exist_ok=False)
    bundle = {"run_id": final_model_id, "model_type": "soft_voting_ensemble" if deploy_ensemble else winner_name,
              "preprocessor": preprocessor, "numeric_features": numeric,
              "category_frequency_mapping": frequency, "ensemble_members":
              [{"name": n, **calibrated_bundles[n]} for n in ensemble_names] if deploy_ensemble else [],
              "ensemble_weights": ensemble_weights if deploy_ensemble else [],
              "selected_model": winner_name, "selected_model_bundle": calibrated_bundles[winner_name],
              "calibration_and_thresholds": "see metadata.json", "domain": "BankSim simulation only"}
    joblib.dump(bundle, artifact_dir / "model.joblib", compress=3)
    metadata = {"run_id": final_model_id, "splits": split_meta, "category_frequency": frequency,
                "tuning_trial_count_per_family": trials_per_family, "fit_sample_rows_from_train_only": int(len(fit_idx)),
                "families": families, "blockers": blockers,
                "family_winners": {n: {k: v for k, v in win.items() if k not in {"model", "p_select"}}
                                   for n, win in family_winners.items()},
                "ensemble_members": ensemble_names, "ensemble_weights_selected_on_select": ensemble_weights,
                "ensemble_select_pr_auc": ensemble_select_pr, "individual_select_winner": winner_name,
              "ensemble_select_f1_at_0_5": ensemble_select_f1,
              "individual_select_f1_at_0_5": best_individual_f1,
              "artifact_selection_criterion": "max select F1 at raw threshold 0.5; threshold calibration remains on frozen threshold split",
                "artifact_choice": "ensemble" if deploy_ensemble else winner_name,
                "c_plus_ablation": ablation, "calibration_and_threshold_rows": final_rows,
                "test_metrics_are_reporting_only": True,
                "feature_policy": "past-only replay features; train-only category frequency encoding; no labels in history updates",
                "synthetic_inr_quarantine": "kept separate and excluded from model selection and performance claims"}
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    (output_dir / "research_push_report.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return {"artifact_dir": str(artifact_dir), "winner": metadata["artifact_choice"],
            "family_winners": metadata["family_winners"], "ensemble_weights": ensemble_weights,
            "leaderboard": str(output_dir / "leaderboard.csv"), "blockers": blockers}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banksim-zip", type=Path, default=Path("archive.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--artifact-root", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--trials-per-family", type=int, default=25)
    parser.add_argument("--fit-sample-rows", type=int, default=160_000)
    args = parser.parse_args()
    print(json.dumps(run(args.banksim_zip, args.output_dir, args.artifact_root, args.seed,
                         args.trials_per_family, args.fit_sample_rows), indent=2))


if __name__ == "__main__":
    main()
