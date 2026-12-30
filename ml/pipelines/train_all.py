"""Multi-dataset SecurePay training & registry pipeline.

Discovers datasets from `ml/datasets/manifest.yaml` (plus any canonical CSV/Parquet
dropped under `data/sources/<name>/`), runs:
  1. Per-dataset chronological training (Arm A / Arm B / Arm C with Platt vs Isotonic
     selection & cold-start recall check).
  2. Combined domain-aware joint training with per-domain calibration so currency/scale
     shifts between USD card data and INR wallet data do not corrupt scores.
  3. Persists versioned runs into `ml/artifacts/registry.json`.

Run:
    python -m ml.pipelines.train_all
    python -m ml.pipelines.train_all --retrain-all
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score
import yaml

from ml.features import ALL_BEHAVIORAL_NUMERIC, TXN_ONLY_CATEGORICAL, TXN_ONLY_NUMERIC
from ml.features.behavioral import build_batch_features
from ml.pipelines.adapters import dataset_is_available, load_dataset_by_spec
from ml.pipelines.data import chronological_three_way_split
from ml.pipelines.explain import (
    ThresholdPolicy,
    compute_behavioral_anomaly_score,
    map_score_to_decision,
)
from ml.pipelines.train import (
    _action_distribution,
    _apply_calibrator,
    _binary_metrics,
    _evaluate_slices,
    _fit_and_select_calibrator,
    _make_preprocessor,
    _select_threshold_under_fpr_budget,
    _tune_anomaly_blend_weight,
)

try:
    from lightgbm import LGBMClassifier, early_stopping
except ImportError:  # Optional dependency; use sklearn's histogram booster below.
    LGBMClassifier = None
    early_stopping = None

DEFAULT_MANIFEST = Path("ml/datasets/manifest.yaml")


def _load_registry(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": 1, "updated_at_utc": None, "active_models": {}, "runs": []}


def _save_registry(path: Path, registry: dict) -> None:
    registry["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def _discover_extra_sources(manifest: dict) -> list[dict]:
    known_ids = {d["id"] for d in manifest.get("datasets", [])}
    sources_root = Path(manifest.get("sources_root", "data/sources"))
    extras: list[dict] = []
    if not sources_root.exists():
        return extras
    for child in sorted(sources_root.iterdir()):
        if child.is_dir() and child.name not in known_ids:
            if any(child.glob("*.csv")) or any(child.glob("*.parquet")):
                extras.append({
                    "id": child.name,
                    "adapter": "canonical_csv",
                    "path": str(child),
                    "domain": child.name,
                    "currency": "UNKNOWN",
                    "enabled": True,
                    "role": "auto_discovered",
                    "notes": f"Auto-discovered source directory {child}",
                })
    return extras


def _train_single_domain(
    df_raw: pd.DataFrame,
    dataset_id: str,
    domain: str,
    currency: str,
    artifacts_root: Path,
    seed: int = 42,
    fpr_step_up: float = 0.05,
    fpr_hold: float = 0.01,
    fpr_reject: float = 0.0025,
) -> dict:
    t0 = time.perf_counter()
    run_id = f"{dataset_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = artifacts_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    feat_df = build_batch_features(df_raw)
    train_df, val_df, test_df, split_meta = chronological_three_way_split(feat_df, 0.60, 0.20)
    val_mid = max(len(val_df) // 2, 1)
    val_cal_df = val_df.iloc[:val_mid].copy()
    val_thr_df = val_df.iloc[val_mid:].copy()

    y_tr = train_df["label"].to_numpy(dtype=np.int8)
    y_vc = val_cal_df["label"].to_numpy(dtype=np.int8)
    y_vt = val_thr_df["label"].to_numpy(dtype=np.int8)
    y_te = test_df["label"].to_numpy(dtype=np.int8)

    # Arm A
    prep_a = _make_preprocessor(TXN_ONLY_NUMERIC, TXN_ONLY_CATEGORICAL, scale=True)
    arm_a = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
    arm_a.fit(prep_a.fit_transform(train_df), y_tr)
    va_a = arm_a.predict_proba(prep_a.transform(val_thr_df))[:, 1]
    thr_a = _select_threshold_under_fpr_budget(y_vt, va_a, fpr_step_up)
    te_a = arm_a.predict_proba(prep_a.transform(test_df))[:, 1]

    # Arm B
    prep_b_s = _make_preprocessor(ALL_BEHAVIORAL_NUMERIC, TXN_ONLY_CATEGORICAL, scale=True)
    X_tr_s, X_vc_s, X_vt_s, X_te_s = (
        prep_b_s.fit_transform(train_df),
        prep_b_s.transform(val_cal_df),
        prep_b_s.transform(val_thr_df),
        prep_b_s.transform(test_df),
    )
    prep_b_t = _make_preprocessor(ALL_BEHAVIORAL_NUMERIC, TXN_ONLY_CATEGORICAL, scale=False)
    X_tr_t, X_vc_t, X_vt_t, X_te_t = (
        prep_b_t.fit_transform(train_df),
        prep_b_t.transform(val_cal_df),
        prep_b_t.transform(val_thr_df),
        prep_b_t.transform(test_df),
    )

    b_lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed).fit(X_tr_s, y_tr)
    b_rf = RandomForestClassifier(
        n_estimators=200, max_depth=14, min_samples_leaf=10,
        class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
    ).fit(X_tr_t, y_tr)
    if LGBMClassifier is not None:
        b_boosted = LGBMClassifier(
            objective="binary", n_estimators=600, learning_rate=0.03,
            num_leaves=31, min_child_samples=40, subsample=0.85,
            colsample_bytree=0.85, reg_lambda=2.0, class_weight="balanced",
            random_state=seed, n_jobs=-1, verbosity=-1,
        )
        b_boosted.fit(X_tr_t, y_tr, eval_set=[(X_vc_t, y_vc)], callbacks=[early_stopping(50, verbose=False)])
        boosted_name = "behavioral_lgbm"
    else:
        print("[SecurePay ML] LightGBM unavailable; using sklearn HistGradientBoosting fallback.")
        b_boosted = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=2.0, early_stopping=True, random_state=seed,
        ).fit(X_tr_t, y_tr)
        boosted_name = "behavioral_hist_gradient_boosting"

    cold_vt = val_thr_df["is_cold_start"].to_numpy(dtype=np.float64) >= 0.5
    has_cold_fraud = bool(cold_vt.any() and (y_vt[cold_vt] == 1).any())
    cands = {
        "behavioral_logreg": (b_lr, prep_b_s, X_vc_s, X_vt_s, X_te_s),
        "behavioral_rf": (b_rf, prep_b_t, X_vc_t, X_vt_t, X_te_t),
        boosted_name: (b_boosted, prep_b_t, X_vc_t, X_vt_t, X_te_t),
    }

    sel = {}
    arm_b_res = {}
    for name, (mdl, _, _, Xv, Xt) in cands.items():
        vp = mdl.predict_proba(Xv)[:, 1]
        thr = _select_threshold_under_fpr_budget(y_vt, vp, fpr_step_up)
        vm = _binary_metrics(y_vt, vp, thr)
        cold_r = float(recall_score(y_vt[cold_vt], (vp[cold_vt] >= thr).astype(int), zero_division=0)) if has_cold_fraud else None
        passes = (not has_cold_fraud) or ((cold_r or 0.0) > 0.0)
        comp = 0.5 * (vm["pr_auc"] or 0.0) + 0.5 * vm["recall"]
        sel[name] = (1 if passes else 0, comp, vm["pr_auc"] or 0.0)
        tp = mdl.predict_proba(Xt)[:, 1]
        arm_b_res[name] = {"val_thr": vm, "test": _binary_metrics(y_te, tp, thr)}

    best_name = max(cands.keys(), key=lambda n: sel[n])
    best_model, best_prep, X_vc_b, X_vt_b, X_te_b = cands[best_name]

    raw_vc = best_model.predict_proba(X_vc_b)[:, 1]
    raw_vt = best_model.predict_proba(X_vt_b)[:, 1]
    raw_te = best_model.predict_proba(X_te_b)[:, 1]

    cal_method, calibrator, cal_evals = _fit_and_select_calibrator(raw_vc, y_vc, raw_vt, y_vt, cold_vt, fpr_step_up)
    cal_vt = _apply_calibrator(cal_method, calibrator, raw_vt)
    cal_te = _apply_calibrator(cal_method, calibrator, raw_te)

    anom_vt = np.array([compute_behavioral_anomaly_score(r) for r in val_thr_df[ALL_BEHAVIORAL_NUMERIC].to_dict("records")])
    anom_te = np.array([compute_behavioral_anomaly_score(r) for r in test_df[ALL_BEHAVIORAL_NUMERIC].to_dict("records")])
    w, blend_evals = _tune_anomaly_blend_weight(cal_vt, anom_vt, y_vt)

    score_vt = np.clip((1.0 - w) * cal_vt + w * anom_vt, 0.0, 1.0)
    score_te = np.clip((1.0 - w) * cal_te + w * anom_te, 0.0, 1.0)

    t_step = _select_threshold_under_fpr_budget(y_vt, score_vt, fpr_step_up)
    t_hold = max(_select_threshold_under_fpr_budget(y_vt, score_vt, fpr_hold), t_step)
    t_rej = max(_select_threshold_under_fpr_budget(y_vt, score_vt, fpr_reject), t_hold)
    policy = ThresholdPolicy(step_up_threshold=t_step, hold_threshold=t_hold, reject_threshold=t_rej)

    # Save bundle compatible with ml/service/app.py
    model_version = f"securepay-{dataset_id}-{best_name}-{run_id}"
    joblib.dump(best_model, out_dir / "model.joblib", compress=3)
    joblib.dump(best_prep, out_dir / "preprocessor.joblib", compress=3)
    joblib.dump({"method": cal_method, "calibrator": calibrator}, out_dir / "calibrator.joblib", compress=3)

    cfg = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "domain": domain,
        "currency": currency,
        "model_version": model_version,
        "selected_model": best_name,
        "calibration_method": cal_method,
        "anomaly_blend_weight": w,
        "policy": policy.to_dict(),
        "numeric_features": ALL_BEHAVIORAL_NUMERIC,
        "categorical_features": TXN_ONLY_CATEGORICAL,
    }
    (out_dir / "threshold_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    te_c = _binary_metrics(y_te, score_te, t_step)
    slices_c = _evaluate_slices(test_df, score_te, t_step)
    metrics = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "domain": domain,
        "currency": currency,
        "split": split_meta,
        "arm_a_test": _binary_metrics(y_te, te_a, thr_a),
        "arm_b_test": {k: v["test"] for k, v in arm_b_res.items()},
        "arm_c_test": te_c,
        "arm_c_slices": slices_c,
        "calibrator_evals": cal_evals,
        "anomaly_blend_sweep": blend_evals,
        "action_distribution": _action_distribution(score_te, policy),
        "policy": policy.to_dict(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "domain": domain,
        "currency": currency,
        "model_version": model_version,
        "selected_model": best_name,
        "calibration_method": cal_method,
        "anomaly_blend_weight": w,
        "artifact_dir": str(out_dir),
        "rows_total": int(len(df_raw)),
        "test_rows": int(len(test_df)),
        "test_fraud_rate": float(y_te.mean()),
        "test_pr_auc": te_c["pr_auc"],
        "test_roc_auc": te_c["roc_auc"],
        "test_f1": te_c["f1"],
        "test_fpr": te_c["fpr"],
        "test_recall": te_c["recall"],
        "test_brier": te_c["brier_score"],
        "cold_start_recall": (slices_c.get("cold_start") or {}).get("recall"),
        "runtime_seconds": metrics["runtime_seconds"],
    }


def _train_joint_domain_aware(datasets: dict[str, pd.DataFrame], artifacts_root: Path, seed: int = 42) -> dict:
    """Train a joint domain-aware model using per-domain chronological splits & calibration."""
    t0 = time.perf_counter()
    run_id = f"joint_multi_domain_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = artifacts_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_parts, vc_parts, vt_parts, te_parts = [], [], [], []
    per_domain_info = {}
    for did, df in datasets.items():
        # Prefix user_id by domain to avoid accidental ID collision across datasets
        scoped = df.copy()
        scoped["user_id"] = did + "::" + scoped["user_id"].astype(str)
        feats = build_batch_features(scoped)
        feats["domain"] = did
        tr, va, te, meta = chronological_three_way_split(feats, 0.60, 0.20)
        mid = max(len(va) // 2, 1)
        tr_parts.append(tr)
        vc_parts.append(va.iloc[:mid].copy())
        vt_parts.append(va.iloc[mid:].copy())
        te_parts.append(te)
        per_domain_info[did] = meta

    tr_all = pd.concat(tr_parts, ignore_index=True)
    vc_all = pd.concat(vc_parts, ignore_index=True)
    vt_all = pd.concat(vt_parts, ignore_index=True)
    te_all = pd.concat(te_parts, ignore_index=True)

    cat_cols = TXN_ONLY_CATEGORICAL + ["domain"]
    prep = _make_preprocessor(ALL_BEHAVIORAL_NUMERIC, cat_cols, scale=False)
    X_tr = prep.fit_transform(tr_all)
    y_tr = tr_all["label"].to_numpy(dtype=np.int8)

    X_vc = prep.transform(vc_all)
    y_vc = vc_all["label"].to_numpy(dtype=np.int8)
    if LGBMClassifier is not None:
        model = LGBMClassifier(
            objective="binary", n_estimators=800, learning_rate=0.03,
            num_leaves=31, min_child_samples=60, subsample=0.85,
            colsample_bytree=0.85, reg_lambda=2.0, class_weight="balanced",
            random_state=seed, n_jobs=-1, verbosity=-1,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_vc, y_vc)], callbacks=[early_stopping(50, verbose=False)])
        joint_model_name = "domain_aware_lgbm"
        joint_model_version = f"securepay-joint-lgbm-{run_id}"
    else:
        model = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=2.0, early_stopping=True, random_state=seed,
        ).fit(X_tr, y_tr)
        joint_model_name = "domain_aware_hist_gradient_boosting"
        joint_model_version = f"securepay-joint-hist-gradient-boosting-{run_id}"

    # Per-domain calibration (Platt) to prevent currency/scale shift corruption
    per_domain_metrics = {}
    per_domain_cal = {}
    for did in datasets.keys():
        vc_d = vc_all[vc_all["domain"] == did]
        vt_d = vt_all[vt_all["domain"] == did]
        te_d = te_all[te_all["domain"] == did]
        raw_vc_d = model.predict_proba(prep.transform(vc_d))[:, 1]
        raw_vt_d = model.predict_proba(prep.transform(vt_d))[:, 1]
        raw_te_d = model.predict_proba(prep.transform(te_d))[:, 1]
        cal = LogisticRegression(solver="lbfgs", max_iter=500)
        cal.fit(raw_vc_d.reshape(-1, 1), vc_d["label"].to_numpy(dtype=np.int8))
        cal_vt_d = np.clip(cal.predict_proba(raw_vt_d.reshape(-1, 1))[:, 1], 0.0, 1.0)
        cal_te_d = np.clip(cal.predict_proba(raw_te_d.reshape(-1, 1))[:, 1], 0.0, 1.0)
        thr_d = _select_threshold_under_fpr_budget(vt_d["label"].to_numpy(dtype=np.int8), cal_vt_d, 0.05)
        per_domain_cal[did] = {"threshold_step_up": float(thr_d)}
        per_domain_metrics[did] = _binary_metrics(te_d["label"].to_numpy(dtype=np.int8), cal_te_d, thr_d)

    # Save joint artifact
    joblib.dump(model, out_dir / "model.joblib", compress=3)
    joblib.dump(prep, out_dir / "preprocessor.joblib", compress=3)
    summary = {
        "run_id": run_id,
        "dataset_id": "joint_multi_domain",
        "domain": "multi_domain",
        "currency": "MIXED_DOMAIN_SCOPED",
        "model_version": joint_model_version,
        "selected_model": joint_model_name,
        "calibration_method": "per_domain_platt",
        "anomaly_blend_weight": 0.0,
        "artifact_dir": str(out_dir),
        "domains": list(datasets.keys()),
        "per_domain_splits": per_domain_info,
        "per_domain_thresholds": per_domain_cal,
        "per_domain_test_metrics": per_domain_metrics,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser(description="Multi-dataset SecurePay training & registry CLI.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--retrain-all", action="store_true", help="Retrain all datasets including IEEE-CIS (instead of reusing existing full run).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    artifacts_root = Path(manifest.get("artifacts_root", "ml/artifacts"))
    registry_path = Path(manifest.get("registry_path", "ml/artifacts/registry.json"))
    registry = _load_registry(registry_path)

    specs = [s for s in manifest.get("datasets", []) if s.get("enabled", True)] + _discover_extra_sources(manifest)
    loaded: dict[str, pd.DataFrame] = {}

    for spec in specs:
        did = spec["id"]
        if not dataset_is_available(spec):
            print(f"[Registry] Skipping unavailable dataset '{did}' (path={spec['path']})")
            continue

        print(f"[Registry] Loading dataset '{did}' ({spec['domain']}, {spec['currency']})...")
        df = load_dataset_by_spec(spec)
        loaded[did] = df

        # Reuse verified full IEEE-CIS run unless --retrain-all is requested
        if did == "ieee_cis" and not args.retrain_all and (artifacts_root / "run_20261229T162407Z" / "metrics.json").exists():
            m = json.loads((artifacts_root / "run_20261229T162407Z" / "metrics.json").read_text(encoding="utf-8"))
            c = m["arm_c_calibrated_adaptive"]
            entry = {
                "run_id": "run_20261229T162407Z",
                "dataset_id": "ieee_cis",
                "domain": spec["domain"],
                "currency": spec["currency"],
                "model_version": "securepay-behavioral_rf-run_20261229T162407Z",
                "selected_model": c["selected_base_model"],
                "calibration_method": c["calibration_method"],
                "anomaly_blend_weight": c["anomaly_blend_weight"],
                "artifact_dir": str(artifacts_root / "run_20261229T162407Z"),
                "rows_total": 590540,
                "test_rows": m["split"]["test_rows"],
                "test_fraud_rate": m["split"]["test_fraud_rate"],
                "test_pr_auc": c["test_at_step_up"]["pr_auc"],
                "test_roc_auc": c["test_at_step_up"]["roc_auc"],
                "test_f1": c["test_at_step_up"]["f1"],
                "test_fpr": c["test_at_step_up"]["fpr"],
                "test_recall": c["test_at_step_up"]["recall"],
                "test_brier": c["test_at_step_up"]["brier_score"],
                "cold_start_recall": (c["test_slices_at_step_up"].get("cold_start") or {}).get("recall"),
                "runtime_seconds": m["runtime_seconds"],
                "reused_existing": True,
            }
            print(f"  Reused verified full IEEE-CIS run: {entry['run_id']} (PR-AUC={entry['test_pr_auc']:.4f})")
        else:
            print(f"  Training single-domain pipeline for '{did}' ({len(df):,} rows)...")
            entry = _train_single_domain(df, did, spec["domain"], spec["currency"], artifacts_root, seed=args.seed)
            print(f"  Done '{did}': {entry['run_id']} | PR-AUC={entry['test_pr_auc']:.4f} | ROC-AUC={entry['test_roc_auc']:.4f} | Brier={entry['test_brier']:.4f}")

        registry["runs"] = [r for r in registry["runs"] if r.get("run_id") != entry["run_id"]]
        registry["runs"].append(entry)
        if spec.get("role") == "demo_primary":
            registry["active_models"]["demo_inr"] = entry["run_id"]
        elif spec.get("role") == "public_benchmark":
            registry["active_models"]["benchmark_ieee_cis"] = entry["run_id"]

    if len(loaded) >= 2:
        print(f"[Registry] Training joint domain-aware model across {list(loaded.keys())}...")
        joint_entry = _train_joint_domain_aware(loaded, artifacts_root, seed=args.seed)
        registry["runs"].append(joint_entry)
        registry["active_models"]["joint_multi_domain"] = joint_entry["run_id"]
        print(f"  Joint run complete: {joint_entry['run_id']} ({joint_entry['runtime_seconds']}s)")

    _save_registry(registry_path, registry)
    print(f"[Registry] Saved registry -> {registry_path}")


if __name__ == "__main__":
    main()
