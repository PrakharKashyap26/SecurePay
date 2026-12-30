"""SecurePay ML training, calibration, thresholding, and evaluation pipeline.

Arms evaluated on a strictly chronological 60/20/20 (train / val / frozen test) split:
  - Arm A: Transaction-only Logistic Regression baseline.
  - Arm B: Behavioral models (Logistic Regression, Random Forest, LightGBM) using
           strictly past-only rolling history features.
  - Arm C: Best Arm B model + probability calibration (Platt vs. Isotonic compared on
           a chronological calibration slice of val) + user-relative anomaly blend +
           deterministic plain-language reason codes + FPR/queue-budgeted thresholds.

Run:
    python -m ml.pipelines.train
    python -m ml.pipelines.train --max-rows 150000
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.features import (
    ALL_BEHAVIORAL_NUMERIC,
    TXN_ONLY_CATEGORICAL,
    TXN_ONLY_NUMERIC,
)
from ml.features.behavioral import build_batch_features
from ml.pipelines.data import chronological_three_way_split, load_ieee_cis_normalized
from ml.pipelines.explain import (
    ThresholdPolicy,
    compute_behavioral_anomaly_score,
    generate_reason_codes,
    map_score_to_decision,
)

try:
    from lightgbm import LGBMClassifier, early_stopping
except ImportError:  # Optional: service import and sklearn training must work without it.
    LGBMClassifier = None
    early_stopping = None


def _make_preprocessor(num_cols: list[str], cat_cols: list[str], scale: bool = True) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )


def _binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else None,
        "brier_score": float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": fpr,
        "alert_rate": float(preds.mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _select_threshold_under_fpr_budget(
    y_true: np.ndarray,
    probs: np.ndarray,
    max_fpr: float,
) -> float:
    """Pick the threshold that maximizes recall subject to FPR <= max_fpr."""
    neg_scores = np.sort(probs[y_true == 0])
    if len(neg_scores) == 0:
        return 0.5
    # Index corresponding to (1 - max_fpr) quantile of negatives
    idx = int(np.ceil((1.0 - max_fpr) * len(neg_scores))) - 1
    idx = min(max(idx, 0), len(neg_scores) - 1)
    # Slightly above that negative score to respect strict FPR budget
    thr = float(neg_scores[idx])
    return min(max(thr, 1e-4), 0.9999)


def _fit_and_select_calibrator(
    raw_cal: np.ndarray,
    y_cal: np.ndarray,
    raw_thr: np.ndarray,
    y_thr: np.ndarray,
    cold_mask_thr: np.ndarray,
    fpr_step_up: float,
) -> tuple[str, object, dict]:
    """Compare Platt (sigmoid) vs Isotonic fit on val_cal, evaluated on val_thr.

    Rejects any calibrator that zeroes out cold-start recall on val_thr (when
    cold-start frauds are present), and selects the option that preserves PR-AUC
    ranking quality with competitive Brier calibration.
    """
    platt = LogisticRegression(solver="lbfgs", max_iter=500)
    platt.fit(raw_cal.reshape(-1, 1), y_cal)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw_cal, y_cal)

    candidates = [("platt", platt), ("isotonic", iso)]
    has_cold_fraud = bool(cold_mask_thr.any() and (y_thr[cold_mask_thr] == 1).any())

    evals: dict[str, dict] = {}
    for name, cal in candidates:
        p_thr = _apply_calibrator(name, cal, raw_thr)
        t_step = _select_threshold_under_fpr_budget(y_thr, p_thr, max_fpr=fpr_step_up)
        m_all = _binary_metrics(y_thr, p_thr, t_step)
        cold_recall = None
        if has_cold_fraud:
            cold_preds = (p_thr[cold_mask_thr] >= t_step).astype(int)
            cold_recall = float(recall_score(y_thr[cold_mask_thr], cold_preds, zero_division=0))
        evals[name] = {
            "val_thr_pr_auc": m_all["pr_auc"] or 0.0,
            "val_thr_roc_auc": m_all["roc_auc"] or 0.0,
            "val_thr_brier": m_all["brier_score"],
            "val_thr_recall_at_step_up": m_all["recall"],
            "val_thr_cold_start_recall": cold_recall,
            "passes_cold_start_check": (not has_cold_fraud) or ((cold_recall or 0.0) > 0.0),
        }

    # Prefer calibrators passing the cold-start recall check; rank by PR-AUC then lower Brier
    ranked = sorted(
        candidates,
        key=lambda item: (
            1 if evals[item[0]]["passes_cold_start_check"] else 0,
            round(evals[item[0]]["val_thr_pr_auc"], 6),
            -evals[item[0]]["val_thr_brier"],
        ),
        reverse=True,
    )
    chosen_name, chosen_cal = ranked[0]
    return chosen_name, chosen_cal, evals


def _tune_anomaly_blend_weight(
    cal_vt: np.ndarray,
    anom_vt: np.ndarray,
    y_vt: np.ndarray,
    weight_grid: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15),
) -> tuple[float, dict[str, float]]:
    """Evaluate anomaly blend weights on val_thr PR-AUC; default to 0.0 if blending hurts or ties."""
    results: dict[str, float] = {}
    base_pr = float(average_precision_score(y_vt, cal_vt)) if len(np.unique(y_vt)) > 1 else 0.0
    best_w = 0.0
    best_pr = base_pr
    for w in weight_grid:
        blended = np.clip((1.0 - w) * cal_vt + w * anom_vt, 0.0, 1.0)
        pr = float(average_precision_score(y_vt, blended)) if len(np.unique(y_vt)) > 1 else 0.0
        results[f"{w:.2f}"] = round(pr, 6)
        if w > 0.0 and pr > best_pr + 1e-6:
            best_pr = pr
            best_w = float(w)
    return best_w, results


def _apply_calibrator(method: str, calibrator: object, raw: np.ndarray) -> np.ndarray:
    if method == "isotonic":
        return np.clip(calibrator.predict(raw), 0.0, 1.0)
    return np.clip(calibrator.predict_proba(raw.reshape(-1, 1))[:, 1], 0.0, 1.0)


def _evaluate_slices(df_eval: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict:
    y = df_eval["label"].to_numpy(dtype=np.int8)
    cold_mask = df_eval["is_cold_start"].to_numpy(dtype=np.float64) >= 0.5
    est_mask = ~cold_mask
    out: dict[str, dict | None] = {}
    for name, mask in [("cold_start", cold_mask), ("established_user", est_mask)]:
        if mask.sum() == 0:
            out[name] = None
        else:
            m = _binary_metrics(y[mask], probs[mask], threshold)
            m["rows"] = int(mask.sum())
            m["fraud_rate"] = float(y[mask].mean())
            out[name] = m
    return out


def _action_distribution(probs: np.ndarray, policy: ThresholdPolicy) -> dict[str, float]:
    actions = {"APPROVE": 0, "STEP_UP": 0, "HOLD": 0, "REJECT": 0}
    for s in probs:
        _, act = map_score_to_decision(float(s), policy)
        actions[act] += 1
    total = max(len(probs), 1)
    return {k: round(v / total, 6) for k, v in actions.items()}


def run_training(
    data_dir: Path,
    artifacts_root: Path,
    max_rows: int | None = None,
    seed: int = 42,
    run_id: str | None = None,
    fpr_step_up: float = 0.05,
    fpr_hold: float = 0.01,
    fpr_reject: float = 0.0025,
    anomaly_blend_weight: float = 0.10,
) -> Path:
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.perf_counter()

    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    out_dir = artifacts_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SecurePay ML] Run ID: {run_id}")
    print(f"[SecurePay ML] Loading IEEE-CIS from {data_dir} (max_rows={max_rows})...")
    raw_df = load_ieee_cis_normalized(data_dir, max_rows=max_rows)
    print(f"[SecurePay ML] Loaded {len(raw_df):,} events; fraud rate={raw_df['label'].mean():.4%}")

    print("[SecurePay ML] Building strictly past-only chronological behavioral features...")
    feat_df = build_batch_features(raw_df)
    del raw_df

    # Chronological 60 / 20 / 20 split (test set stays frozen & untouched during tuning)
    train_df, val_df, test_df, split_meta = chronological_three_way_split(feat_df, 0.60, 0.20)
    del feat_df

    # Split validation chronologically into two halves:
    #   val_cal (first half): fit probability calibrator
    #   val_thr (second half): select operating thresholds & pick best Arm B model
    val_mid = len(val_df) // 2
    val_cal_df = val_df.iloc[:val_mid].copy()
    val_thr_df = val_df.iloc[val_mid:].copy()

    # Leakage assertion: strictly non-overlapping time boundaries
    assert train_df["timestamp_sec"].max() < val_cal_df["timestamp_sec"].min(), "Leakage: train overlaps val_cal!"
    assert val_cal_df["timestamp_sec"].max() <= val_thr_df["timestamp_sec"].min(), "Leakage: val_cal overlaps val_thr!"
    assert val_thr_df["timestamp_sec"].max() < test_df["timestamp_sec"].min(), "Leakage: val overlaps test!"

    y_tr = train_df["label"].to_numpy(dtype=np.int8)
    y_val_cal = val_cal_df["label"].to_numpy(dtype=np.int8)
    y_val_thr = val_thr_df["label"].to_numpy(dtype=np.int8)
    y_test = test_df["label"].to_numpy(dtype=np.int8)

    # ------------------------------------------------------------------
    # Arm A: Transaction-only Logistic Regression Baseline
    # ------------------------------------------------------------------
    print("[SecurePay ML] Training Arm A (Transaction-only Logistic Regression)...")
    prep_a = _make_preprocessor(TXN_ONLY_NUMERIC, TXN_ONLY_CATEGORICAL, scale=True)
    X_tr_a = prep_a.fit_transform(train_df)
    X_vt_a = prep_a.transform(val_thr_df)
    X_te_a = prep_a.transform(test_df)

    arm_a = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
    arm_a.fit(X_tr_a, y_tr)
    va_probs_a = arm_a.predict_proba(X_vt_a)[:, 1]
    thr_a = _select_threshold_under_fpr_budget(y_val_thr, va_probs_a, max_fpr=fpr_step_up)
    te_probs_a = arm_a.predict_proba(X_te_a)[:, 1]

    # ------------------------------------------------------------------
    # Arm B: Behavioral Models (LogReg, Random Forest, LightGBM)
    # ------------------------------------------------------------------
    print("[SecurePay ML] Fitting Arm B preprocessor (train-only)...")
    prep_b_scaled = _make_preprocessor(ALL_BEHAVIORAL_NUMERIC, TXN_ONLY_CATEGORICAL, scale=True)
    X_tr_bs = prep_b_scaled.fit_transform(train_df)
    X_vc_bs = prep_b_scaled.transform(val_cal_df)
    X_vt_bs = prep_b_scaled.transform(val_thr_df)
    X_te_bs = prep_b_scaled.transform(test_df)

    prep_b_tree = _make_preprocessor(ALL_BEHAVIORAL_NUMERIC, TXN_ONLY_CATEGORICAL, scale=False)
    X_tr_bt = prep_b_tree.fit_transform(train_df)
    X_vc_bt = prep_b_tree.transform(val_cal_df)
    X_vt_bt = prep_b_tree.transform(val_thr_df)
    X_te_bt = prep_b_tree.transform(test_df)

    print("[SecurePay ML] Training Arm B1 (Behavioral Logistic Regression)...")
    b_lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
    b_lr.fit(X_tr_bs, y_tr)

    print("[SecurePay ML] Training Arm B2 (Behavioral Random Forest)...")
    b_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=20,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    b_rf.fit(X_tr_bt, y_tr)

    candidates = {
        "behavioral_logreg": (b_lr, prep_b_scaled, X_vc_bs, X_vt_bs, X_te_bs),
        "behavioral_rf": (b_rf, prep_b_tree, X_vc_bt, X_vt_bt, X_te_bt),
    }
    if LGBMClassifier is not None:
        print("[SecurePay ML] Training Arm B3 (Behavioral LightGBM)...")
        b_boosted = LGBMClassifier(
            objective="binary", n_estimators=1200, learning_rate=0.03,
            num_leaves=48, min_child_samples=80, subsample=0.85,
            colsample_bytree=0.85, reg_lambda=2.0, class_weight="balanced",
            random_state=seed, n_jobs=-1, verbosity=-1,
        )
        b_boosted.fit(X_tr_bt, y_tr, eval_set=[(X_vc_bt, y_val_cal)],
                      callbacks=[early_stopping(75, verbose=False)])
        candidates["behavioral_lgbm"] = (b_boosted, prep_b_tree, X_vc_bt, X_vt_bt, X_te_bt)
    else:
        print("[SecurePay ML] LightGBM unavailable; using sklearn HistGradientBoosting fallback.")
        b_boosted = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=2.0, early_stopping=True, random_state=seed,
        ).fit(X_tr_bt, y_tr)
        candidates["behavioral_hist_gradient_boosting"] = (
            b_boosted, prep_b_tree, X_vc_bt, X_vt_bt, X_te_bt
        )

    arm_b_results: dict[str, dict] = {}
    cold_mask_vt = val_thr_df["is_cold_start"].to_numpy(dtype=np.float64) >= 0.5
    has_cold_fraud_vt = bool(cold_mask_vt.any() and (y_val_thr[cold_mask_vt] == 1).any())

    selection_scores: dict[str, dict] = {}
    for name, (mdl, _, _, X_vt, X_te) in candidates.items():
        vp = mdl.predict_proba(X_vt)[:, 1]
        thr = _select_threshold_under_fpr_budget(y_val_thr, vp, max_fpr=fpr_step_up)
        val_m = _binary_metrics(y_val_thr, vp, thr)
        cold_recall_vt = None
        if has_cold_fraud_vt:
            cold_preds_vt = (vp[cold_mask_vt] >= thr).astype(int)
            cold_recall_vt = float(recall_score(y_val_thr[cold_mask_vt], cold_preds_vt, zero_division=0))
        passes_cold = (not has_cold_fraud_vt) or ((cold_recall_vt or 0.0) > 0.0)
        composite = 0.5 * (val_m["pr_auc"] or 0.0) + 0.5 * val_m["recall"]
        selection_scores[name] = {
            "val_thr_pr_auc": float(val_m["pr_auc"] or 0.0),
            "val_thr_recall_at_5pct_fpr": float(val_m["recall"]),
            "val_thr_cold_start_recall": cold_recall_vt,
            "passes_cold_start_check": passes_cold,
            "composite_score": float(composite),
        }

        tp = mdl.predict_proba(X_te)[:, 1]
        te_m = _binary_metrics(y_test, tp, thr)
        arm_b_results[name] = {
            "selection": selection_scores[name],
            "val_thr": val_m,
            "test": te_m,
            "test_slices": _evaluate_slices(test_df, tp, thr),
        }

    # Select winner by cold-start sanity check, then composite (0.5*PR-AUC + 0.5*Recall@5%FPR), then PR-AUC
    best_name = max(
        candidates.keys(),
        key=lambda n: (
            1 if selection_scores[n]["passes_cold_start_check"] else 0,
            selection_scores[n]["composite_score"],
            selection_scores[n]["val_thr_pr_auc"],
        ),
    )
    best_sel = selection_scores[best_name]
    print(
        f"[SecurePay ML] Selected best Arm B model on val_thr: {best_name} "
        f"(PR-AUC={best_sel['val_thr_pr_auc']:.4f}, Recall@5%FPR={best_sel['val_thr_recall_at_5pct_fpr']:.4f}, "
        f"Composite={best_sel['composite_score']:.4f}, ColdRecall={best_sel['val_thr_cold_start_recall']})"
    )
    best_model, best_prep, X_vc_best, X_vt_best, X_te_best = candidates[best_name]

    # ------------------------------------------------------------------
    # Arm C: Calibrated Probability + User-Relative Anomaly Signal
    # ------------------------------------------------------------------
    print("[SecurePay ML] Comparing Platt vs Isotonic calibrators on val_thr...")
    raw_vc = best_model.predict_proba(X_vc_best)[:, 1]
    raw_vt = best_model.predict_proba(X_vt_best)[:, 1]
    raw_te = best_model.predict_proba(X_te_best)[:, 1]

    cal_method, calibrator, cal_evals = _fit_and_select_calibrator(
        raw_vc, y_val_cal, raw_vt, y_val_thr, cold_mask_vt, fpr_step_up
    )
    print(f"[SecurePay ML] Selected calibrator: {cal_method} | evals={json.dumps(cal_evals)}")
    cal_vt = _apply_calibrator(cal_method, calibrator, raw_vt)
    cal_te = _apply_calibrator(cal_method, calibrator, raw_te)

    # Lightweight deterministic user-relative anomaly scores
    anom_vt = np.array([
        compute_behavioral_anomaly_score(row)
        for row in val_thr_df[ALL_BEHAVIORAL_NUMERIC].to_dict(orient="records")
    ], dtype=np.float64)
    anom_te = np.array([
        compute_behavioral_anomaly_score(row)
        for row in test_df[ALL_BEHAVIORAL_NUMERIC].to_dict(orient="records")
    ], dtype=np.float64)

    w, blend_evals = _tune_anomaly_blend_weight(cal_vt, anom_vt, y_val_thr)
    print(f"[SecurePay ML] Selected anomaly_blend_weight={w:.2f} (val_thr PR-AUC sweep={blend_evals})")
    score_vt_c = np.clip((1.0 - w) * cal_vt + w * anom_vt, 0.0, 1.0)
    score_te_c = np.clip((1.0 - w) * cal_te + w * anom_te, 0.0, 1.0)

    # Budgeted thresholds strictly from val_thr
    t_step = _select_threshold_under_fpr_budget(y_val_thr, score_vt_c, max_fpr=fpr_step_up)
    t_hold = max(_select_threshold_under_fpr_budget(y_val_thr, score_vt_c, max_fpr=fpr_hold), t_step)
    t_rej = max(_select_threshold_under_fpr_budget(y_val_thr, score_vt_c, max_fpr=fpr_reject), t_hold)
    policy = ThresholdPolicy(step_up_threshold=t_step, hold_threshold=t_hold, reject_threshold=t_rej)

    # Evaluate Arm C on untouched frozen test set
    arm_c_val = _binary_metrics(y_val_thr, score_vt_c, t_step)
    arm_c_test_step = _binary_metrics(y_test, score_te_c, t_step)
    arm_c_test_hold = _binary_metrics(y_test, score_te_c, t_hold)
    arm_c_test_reject = _binary_metrics(y_test, score_te_c, t_rej)
    arm_c_slices = _evaluate_slices(test_df, score_te_c, t_step)

    # Error analysis samples (FP & FN at hold threshold) with deterministic plain-language reasons
    preds_hold_te = (score_te_c >= t_hold).astype(int)
    fp_idx = np.where((preds_hold_te == 1) & (y_test == 0))[0]
    fn_idx = np.where((preds_hold_te == 0) & (y_test == 1))[0]

    def _sample_errors(indices: np.ndarray, limit: int = 10) -> list[dict]:
        chosen = indices[:limit]
        samples = []
        for idx in chosen:
            row = test_df.iloc[int(idx)].to_dict()
            sc = float(score_te_c[int(idx)])
            band, act = map_score_to_decision(sc, policy)
            reasons = generate_reason_codes(row, sc, policy)
            samples.append({
                "transaction_id": int(row["transaction_id"]),
                "user_id": str(row["user_id"]),
                "amount": float(row["tx_amount"]),
                "label": int(row["label"]),
                "risk_score": round(sc, 6),
                "risk_band": band,
                "recommended_action": act,
                "is_cold_start": bool(row["is_cold_start"] >= 0.5),
                "reason_codes": reasons,
            })
        return samples

    error_analysis = {
        "evaluated_at_threshold": "hold_threshold",
        "hold_threshold": float(t_hold),
        "false_positive_count": int(len(fp_idx)),
        "false_negative_count": int(len(fn_idx)),
        "sample_false_positives": _sample_errors(fp_idx, 10),
        "sample_false_negatives": _sample_errors(fn_idx, 10),
    }

    # Persist artifacts
    joblib.dump(best_model, out_dir / "model.joblib", compress=3)
    joblib.dump(best_prep, out_dir / "preprocessor.joblib", compress=3)
    joblib.dump({"method": cal_method, "calibrator": calibrator}, out_dir / "calibrator.joblib", compress=3)
    joblib.dump({"model": arm_a, "preprocessor": prep_a}, out_dir / "arm_a_baseline.joblib", compress=3)

    threshold_config = {
        "run_id": run_id,
        "model_version": f"securepay-{best_name}-{run_id}",
        "selected_model": best_name,
        "calibration_method": cal_method,
        "anomaly_blend_weight": w,
        "fpr_budgets": {
            "step_up": fpr_step_up,
            "hold": fpr_hold,
            "reject": fpr_reject,
        },
        "policy": policy.to_dict(),
        "numeric_features": ALL_BEHAVIORAL_NUMERIC,
        "categorical_features": TXN_ONLY_CATEGORICAL,
    }
    (out_dir / "threshold_config.json").write_text(json.dumps(threshold_config, indent=2), encoding="utf-8")

    metrics = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "IEEE-CIS Fraud Detection (Kaggle train split)",
            "max_rows": max_rows,
            "entity_key_proxy": "card1 + addr1",
            "note": "Anonymized card-not-present competition data; not validated for live UPI or bank deployment.",
        },
        "split": split_meta,
        "val_cal_rows": int(len(val_cal_df)),
        "val_thr_rows": int(len(val_thr_df)),
        "arm_a_txn_only_logreg": {
            "val_thr": _binary_metrics(y_val_thr, va_probs_a, thr_a),
            "test": _binary_metrics(y_test, te_probs_a, thr_a),
            "test_slices": _evaluate_slices(test_df, te_probs_a, thr_a),
        },
        "arm_b_behavioral": arm_b_results,
        "arm_c_calibrated_adaptive": {
            "selected_base_model": best_name,
            "calibration_method": cal_method,
            "calibrator_comparison_val_thr": cal_evals,
            "anomaly_blend_weight": w,
            "anomaly_blend_sweep_val_thr_pr_auc": blend_evals,
            "policy": policy.to_dict(),
            "val_thr_at_step_up": arm_c_val,
            "test_at_step_up": arm_c_test_step,
            "test_at_hold": arm_c_test_hold,
            "test_at_reject": arm_c_test_reject,
            "test_slices_at_step_up": arm_c_slices,
            "test_action_distribution": _action_distribution(score_te_c, policy),
            "test_legit_friction_rate": float(
                ((score_te_c[y_test == 0] >= t_step).mean()) if (y_test == 0).any() else 0.0
            ),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "error_analysis.json").write_text(json.dumps(error_analysis, indent=2), encoding="utf-8")
    (artifacts_root / "latest_run.txt").write_text(run_id, encoding="utf-8")

    print(f"[SecurePay ML] Completed in {metrics['runtime_seconds']}s -> {out_dir}")
    print(f"  Arm A (txn-only LR)   Test PR-AUC={metrics['arm_a_txn_only_logreg']['test']['pr_auc']:.4f} | ROC-AUC={metrics['arm_a_txn_only_logreg']['test']['roc_auc']:.4f}")
    for name, res in arm_b_results.items():
        print(f"  Arm B ({name:17s}) Test PR-AUC={res['test']['pr_auc']:.4f} | ROC-AUC={res['test']['roc_auc']:.4f}")
    c_step = metrics["arm_c_calibrated_adaptive"]["test_at_step_up"]
    print(f"  Arm C (Cal+Anom)      Test PR-AUC={c_step['pr_auc']:.4f} | ROC-AUC={c_step['roc_auc']:.4f} | Brier={c_step['brier_score']:.4f} | Recall@5%FPR={c_step['recall']:.4f}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SecurePay ML fraud scoring pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sources/ieee_cis"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--max-rows", type=int, default=150000, help="Row limit for fast reproducible local run (use 0 for full dataset).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()
    max_rows = None if args.max_rows == 0 else args.max_rows
    run_training(
        data_dir=args.data_dir,
        artifacts_root=args.artifacts_dir,
        max_rows=max_rows,
        seed=args.seed,
        run_id=args.run_id,
    )


if __name__ == "__main__":
    main()
