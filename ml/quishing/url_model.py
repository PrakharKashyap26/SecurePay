"""Lexical-only, offline PhiUSIIL URL phishing model and grouped evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import ipaddress
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

from ml.quishing.qr_parser import url_only_details

URL_COLUMN = "URL"
SOURCE_LABEL_COLUMN = "label"
FORBIDDEN_SOURCE_COLUMNS = {"FILENAME", "URLSimilarityIndex", "Domain", "TLD"}
BRAND_TOKENS = ("paypal", "apple", "google", "microsoft", "amazon", "netflix", "bank", "visa", "mastercard", "upi")
SUSPICIOUS_TOKENS = ("login", "signin", "verify", "secure", "update", "wallet", "payment", "urgent", "claim", "bonus", "support")
MULTI_LABEL_SUFFIXES = {"co.uk", "org.uk", "ac.uk", "com.au", "net.au", "org.au", "co.in", "firm.in",
                        "net.in", "org.in", "gen.in", "ind.in", "co.jp", "ne.jp", "com.br", "com.mx",
                        "co.nz", "com.sg", "com.my", "com.tr", "com.cn", "com.hk", "com.tw", "co.za"}


def registrable_domain(url: str) -> str:
    """Offline eTLD+1 approximation with common multi-label public suffixes.

    It intentionally never consults the network. Unknown suffixes fall back to
    the last two hostname labels; the report records this public-suffix caveat.
    """
    text = str(url or "").strip()
    try:
        parsed = urlsplit(text if "://" in text else "//" + text)
        host = (parsed.hostname or "").encode("idna").decode("ascii").casefold().rstrip(".")
    except (UnicodeError, ValueError):
        return "__invalid__"
    if not host:
        return "__invalid__"
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        pass
    labels = host.split(".")
    if len(labels) < 2:
        return host
    suffix2 = ".".join(labels[-2:])
    return ".".join(labels[-3:]) if suffix2 in MULTI_LABEL_SUFFIXES and len(labels) >= 3 else suffix2


def extract_url_features(url: str) -> dict[str, float]:
    """Derive lexical URL features only; no DNS, HTTP, HTML, or page access."""
    text = str(url or "").strip()
    parsed_text = text if "://" in text else "//" + text
    parsed = urlsplit(parsed_text)
    host = (parsed.hostname or "").casefold()
    path, query = parsed.path or "", parsed.query or ""
    lowered = text.casefold()
    chars = Counter(text)
    entropy = -sum((n / max(len(text), 1)) * math.log2(n / max(len(text), 1)) for n in chars.values())
    alnum = sum(ch.isalnum() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    special = sum(not ch.isalnum() for ch in text)
    labels = [x for x in host.split(".") if x]
    subdomain_count = max(len(labels) - len(registrable_domain(text).split(".")), 0)
    try:
        ipaddress.ip_address(host.strip("[]"))
        is_ip = 1.0
    except ValueError:
        is_ip = 0.0
    return {
        "url_length": float(len(text)), "host_length": float(len(host)), "path_length": float(len(path)),
        "query_length": float(len(query)), "url_entropy": float(entropy),
        "digit_ratio": digits / max(len(text), 1), "special_ratio": special / max(len(text), 1),
        "letter_ratio": sum(ch.isalpha() for ch in text) / max(len(text), 1),
        "subdomain_count": float(subdomain_count), "https": float(parsed.scheme.casefold() == "https"),
        "ip_host": is_ip, "punycode": float("xn--" in host),
        "path_depth": float(len([x for x in path.split("/") if x])),
        "query_depth": float(len([x for x in query.split("&") if x])),
        "equals_count": float(query.count("=")), "at_sign_count": float(text.count("@")),
        "hyphen_count": float(host.count("-")), "dot_count": float(host.count(".")),
        "suspicious_token_count": float(sum(token in lowered for token in SUSPICIOUS_TOKENS)),
        "brand_token_count": float(sum(token in lowered for token in BRAND_TOKENS)),
        "brand_in_subdomain_or_path": float(any(token in (".".join(labels[:-2]) + path + query).casefold()
                                                   for token in BRAND_TOKENS)),
        "has_port": float(parsed.port is not None) if _safe_port(parsed) else 0.0,
        "has_fragment": float(bool(parsed.fragment)), "host_has_underscore": float("_" in host),
        "host_is_single_label": float(bool(host) and "." not in host),
        "alpha_numeric_ratio": alnum / max(len(text), 1),
    }


def _safe_port(parsed) -> bool:
    try:
        _ = parsed.port
        return True
    except ValueError:
        return False


def load_dataset(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Read ONLY URL and label, explicitly invert PhiUSIIL labels (0=phish)."""
    source = pd.read_csv(path, usecols=[URL_COLUMN, SOURCE_LABEL_COLUMN])
    source = source.dropna(subset=[URL_COLUMN, SOURCE_LABEL_COLUMN]).copy()
    source[URL_COLUMN] = source[URL_COLUMN].astype(str)
    labels = source[SOURCE_LABEL_COLUMN].astype(int).to_numpy()
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("PhiUSIIL label must contain only 0 and 1")
    y_phishing = (labels == 0).astype(np.int8)
    X = pd.DataFrame.from_records([extract_url_features(x) for x in source[URL_COLUMN]])
    groups = np.asarray([registrable_domain(x) for x in source[URL_COLUMN]], dtype=object)
    # Keep the original URL string separate for train-fitted character TF-IDF.
    X.attrs["raw_urls"] = source[URL_COLUMN].tolist()
    return X, y_phishing, groups


def grouped_splits(groups: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    """Freeze disjoint domain groups into 60/20/20 train/calibration/test."""
    indices = np.arange(len(groups))
    first = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_cal_idx, test_idx = next(first.split(indices, groups=groups))
    train_cal_groups = groups[train_cal_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
    train_rel, cal_rel = next(second.split(train_cal_idx, groups=train_cal_groups))
    train_idx, cal_idx = train_cal_idx[train_rel], train_cal_idx[cal_rel]
    domain_sets = {name: set(groups[idx]) for name, idx in (("train", train_idx), ("calibration", cal_idx), ("test", test_idx))}
    if domain_sets["train"] & domain_sets["calibration"] or domain_sets["train"] & domain_sets["test"] or domain_sets["calibration"] & domain_sets["test"]:
        raise AssertionError("Registrable-domain leakage across splits")
    return {"train": train_idx, "calibration": cal_idx, "test": test_idx}


def _calibrators(raw_fit: np.ndarray, y_fit: np.ndarray, raw_check: np.ndarray,
                 y_check: np.ndarray) -> tuple[str, dict[str, Any], dict[str, dict[str, float]]]:
    candidates: dict[str, Any] = {
        "sigmoid": LogisticRegression(max_iter=500, random_state=42).fit(raw_fit.reshape(-1, 1), y_fit),
        "isotonic": IsotonicRegression(out_of_bounds="clip").fit(raw_fit, y_fit),
    }
    probs = {"sigmoid": candidates["sigmoid"].predict_proba(raw_check.reshape(-1, 1))[:, 1],
             "isotonic": candidates["isotonic"].predict(raw_check)}
    quality = {name: {"brier": float(brier_score_loss(y_check, p)),
                      "log_loss": float(log_loss(y_check, np.clip(p, 1e-8, 1 - 1e-8), labels=[0, 1]))}
               for name, p in probs.items()}
    selected = min(quality, key=lambda name: (quality[name]["brier"], quality[name]["log_loss"]))
    return selected, candidates, quality


def _apply_cal(method: str, calibrator: Any, raw: np.ndarray) -> np.ndarray:
    if method == "sigmoid":
        return calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]
    if method == "isotonic":
        return calibrator.predict(raw)
    return np.clip(raw, 0.0, 1.0)


def _latency(model: Any, calibrator: Any, method: str, X: pd.DataFrame) -> list[float]:
    rows = X.iloc[:min(1000, len(X))]
    samples = []
    for i in range(len(rows)):
        start = time.perf_counter_ns()
        raw = model.predict_proba(rows.iloc[[i]])[:, 1]
        _apply_cal(method, calibrator, raw)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return [float(np.percentile(samples, p)) for p in (50, 95, 99)]


def run(dataset_path: Path, output_dir: Path = Path("results"), artifact_root: Path = Path("ml/artifacts"), seed: int = 42) -> dict[str, Any]:
    X, y, groups = load_dataset(dataset_path)
    splits = grouped_splits(groups, seed)
    # Internal train-only domain holdout selects the candidate. Calibration and
    # test domains do not take part in estimator selection.
    train_idx = splits["train"]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed + 2)
    fit_rel, select_rel = next(inner.split(train_idx, groups=groups[train_idx]))
    fit_idx, select_idx = train_idx[fit_rel], train_idx[select_rel]
    specs = [
        ("logistic_regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=600, class_weight=None, random_state=seed))),
        ("hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=24, min_samples_leaf=40, l2_regularization=1.0, random_state=seed)),
        ("random_forest", RandomForestClassifier(n_estimators=140, max_depth=18, min_samples_leaf=8, n_jobs=-1, random_state=seed)),
    ]
    reports = []
    selection_scores = {}
    fitted = {}
    for name, model in specs:
        model.fit(X.iloc[fit_idx], y[fit_idx])
        p_select = model.predict_proba(X.iloc[select_idx])[:, 1]
        selection_scores[name] = float(average_precision_score(y[select_idx], p_select))
        fitted[name] = model
    winner_name = max(selection_scores, key=selection_scores.get)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = artifact_root / f"quishing_{run_id}"
    artifact_dir.mkdir(parents=False, exist_ok=False)

    cal_idx, test_idx = splits["calibration"], splits["test"]
    # Domain-held halves within calibration choose the calibration family; then
    # the selected family is refit on all calibration domains.
    cal_groups = groups[cal_idx]
    cal_half = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 3)
    cal_fit_rel, cal_check_rel = next(cal_half.split(cal_idx, groups=cal_groups))
    bundle_for_service = None
    for name, _ in specs:
        model = dict(specs)[name]
        model.fit(X.iloc[train_idx], y[train_idx])
        raw_cal = model.predict_proba(X.iloc[cal_idx])[:, 1]
        y_cal = y[cal_idx]
        try:
            cal_method, _, cal_quality = _calibrators(
                raw_cal[cal_fit_rel], y_cal[cal_fit_rel], raw_cal[cal_check_rel], y_cal[cal_check_rel])
            if cal_method == "sigmoid":
                final_cal = LogisticRegression(max_iter=500, random_state=seed).fit(raw_cal.reshape(-1, 1), y_cal)
            else:
                final_cal = IsotonicRegression(out_of_bounds="clip").fit(raw_cal, y_cal)
        except (ValueError, FloatingPointError) as exc:
            cal_method = "riskIndex"
            final_cal = None
            cal_quality = {"riskIndex_fallback": {"reason": str(exc)}}
        raw_test = model.predict_proba(X.iloc[test_idx])[:, 1]
        p_test = _apply_cal(cal_method, final_cal, raw_test)
        y_test = y[test_idx]
        pred = p_test >= 0.5
        latency = _latency(model, final_cal, cal_method, X.iloc[test_idx])
        row = {
            "dataset": "PhiUSIIL lexical URL subset", "split": "registrable-domain grouped train/calibration/test",
            "seed": seed, "model": name, "feature_set": "URL lexical only", "calibration": cal_method,
            "threshold": 0.5, "PR-AUC": float(average_precision_score(y_test, p_test)),
            "ROC-AUC": float(roc_auc_score(y_test, p_test)), "F1": float(f1_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "Brier": float(brier_score_loss(y_test, p_test)),
            "p50_latency_ms": latency[0], "p95_latency_ms": latency[1], "p99_latency_ms": latency[2],
            "calibration_holdout_quality": cal_quality,
            "selection_PR_AUC_train_domains_only": selection_scores[name],
        }
        reports.append(row)
        if name == winner_name:
            bundle_for_service = {"run_id": run_id, "model_name": name, "feature_names": list(X.columns),
                                  "model": model, "calibration_method": cal_method,
                                  "calibrator": final_cal, "threshold": 0.5,
                                  "training_domain_split": {k: {"rows": int(len(v)), "domains": int(len(set(groups[v])))}
                                                            for k, v in splits.items()},
                                  "label_mapping": {"source_1_legitimate": 0, "source_0_phishing": 1}}

    leaderboard = pd.DataFrame(reports)
    leaderboard.drop(columns=["calibration_holdout_quality"], inplace=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(output_dir / "quishing_leaderboard.csv", index=False)
    # Keep detailed calibration diagnostics separately in the report.
    domain_report = {name: {"rows": int(len(idx)), "domains": int(len(set(groups[idx]))),
                            "legitimate": int(np.sum(y[idx] == 0)), "phishing": int(np.sum(y[idx] == 1))}
                     for name, idx in splits.items()}
    from ml.quishing.qr_fixtures import generate_heldout_fixtures
    fixture_paths = generate_heldout_fixtures(dataset_path, output_dir / "quishing_fixtures", seed)
    metadata = {"run_id": run_id, "dataset_path": str(dataset_path), "rows": int(len(y)),
                "source_label_mapping": "PhiUSIIL source label 1=legitimate, 0=phishing; y_phishing=(label==0)",
                "features": list(X.columns), "feature_policy": "URL lexical only; no FILENAME, URLSimilarityIndex, HTML/DOM, or remote page fetch",
                "registrable_domain_split": domain_report, "winner_by_train_domain_validation": winner_name,
                "test_only_synthetic_qr_fixtures": fixture_paths,
                "selection_scores": selection_scores,
                "dataset_domain_caveat": "Registrable domain uses an offline common multi-label suffix list and last-two-label fallback; unknown public suffixes can be grouped approximately.",
                "performance_caveat": "High scores on this corpus are dataset-specific and may reflect its collection/labeling process; they are not evidence of real-world campaign generalization or performance on fresh live URLs.",
                "model_results": reports}
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    joblib.dump(bundle_for_service, artifact_dir / "model.joblib", compress=3)
    (output_dir / "quishing_report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"run_id": run_id, "artifact_dir": str(artifact_dir), "leaderboard": str(output_dir / "quishing_leaderboard.csv"),
            "winner": winner_name, "results": reports, "split": domain_report}


def score_url(bundle: dict[str, Any], url: str) -> dict[str, Any]:
    row = pd.DataFrame([extract_url_features(url)], columns=bundle["feature_names"])
    if bundle.get("char_vectorizer") is not None:
        from scipy.sparse import hstack, csr_matrix
        char = bundle["char_vectorizer"].transform([url])
        if bundle.get("stacked"):
            char_p = bundle["char_model"].predict_proba(char)[:, 1]
            row = hstack([csr_matrix(row.to_numpy(dtype=float)), csr_matrix(char_p.reshape(-1, 1))], format="csr")
        else:
            row = char
    raw = bundle["model"].predict_proba(row)[:, 1]
    p = float(_apply_cal(bundle["calibration_method"], bundle["calibrator"], raw)[0])
    return {"urlPhishingProbabilityPct": round(p * 100.0, 4), "riskIndex": round(p * 100.0, 2)}


def _operating_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = p >= threshold
    positives = max(int(np.sum(y == 1)), 1)
    negatives = max(int(np.sum(y == 0)), 1)
    return {"PR-AUC": float(average_precision_score(y, p)), "ROC-AUC": float(roc_auc_score(y, p)),
            "F1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(np.sum((y == 1) & pred) / max(int(pred.sum()), 1)),
            "recall": float(np.sum((y == 1) & pred) / positives),
            "FPR": float(np.sum((y == 0) & pred) / negatives),
            "Brier": float(brier_score_loss(y, p))}


def _quick_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return _operating_metrics(y, p, 0.5)


def _latency_one(model: Any, X: Any, dense: bool = False, n: int = 100) -> list[float]:
    values = []
    for i in range(min(n, X.shape[0])):
        item = X[i:i + 1]
        if dense and hasattr(item, "toarray"):
            item = item.toarray()
        start = time.perf_counter_ns(); model.predict_proba(item); values.append((time.perf_counter_ns() - start) / 1e6)
    return [float(np.percentile(values, q)) for q in (50, 95, 99)]


def _thresholds(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.r_[0.0, p, 1.0])
    f1_threshold = max(candidates, key=lambda t: (f1_score(y, p >= t, zero_division=0), t))
    eligible = []
    for threshold in candidates:
        pred = p >= threshold
        fpr = np.sum((y == 0) & pred) / max(int(np.sum(y == 0)), 1)
        recall = np.sum((y == 1) & pred) / max(int(np.sum(y == 1)), 1)
        if fpr <= 0.002:
            eligible.append((recall, threshold))
    fpr_threshold = max(eligible, default=(0.0, 1.0), key=lambda pair: (pair[0], pair[1]))[1]
    return float(f1_threshold), float(fpr_threshold)


def _char_oof(urls: np.ndarray, y: np.ndarray, groups: np.ndarray, rows: np.ndarray,
              seed: int) -> np.ndarray:
    """Group-fold OOF char probabilities; every fold model excludes its scored domains."""
    result = np.zeros(len(rows), dtype=float)
    folds = GroupKFold(n_splits=5)
    for train_rel, valid_rel in folds.split(rows, y[rows], groups[rows]):
        train_rows, valid_rows = rows[train_rel], rows[valid_rel]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000,
                                     min_df=2, max_df=0.995, sublinear_tf=True, dtype=np.float32)
        train_text = vectorizer.fit_transform(urls[train_rows].tolist())
        valid_text = vectorizer.transform(urls[valid_rows].tolist())
        model = LogisticRegression(C=4.0, max_iter=500, solver="liblinear", random_state=seed)
        model.fit(train_text, y[train_rows])
        result[valid_rel] = model.predict_proba(valid_text)[:, 1]
    return result


def run_push(dataset_path: Path, output_dir: Path, artifact_root: Path, seed: int = 42) -> dict[str, Any]:
    """Select lexical and char-stacked candidates on train domains only; test once."""
    from scipy.sparse import csr_matrix, hstack

    lexical, y, groups = load_dataset(dataset_path)
    urls = np.asarray(lexical.attrs["raw_urls"], dtype=object)
    splits = grouped_splits(groups, seed)
    train_idx, cal_idx, test_idx = splits["train"], splits["calibration"], splits["test"]
    # Select is carved by domain groups from the frozen train partition; no
    # calibration/test-domain data participates in vocabulary or tuning.
    inner = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed + 2)
    fit_rel, select_rel = next(inner.split(train_idx, groups=groups[train_idx]))
    fit_idx, select_idx = train_idx[fit_rel], train_idx[select_rel]

    # Strict validation: both vectorizer and char estimator fit only fit_idx.
    # Stacking training rows use group-OOF char probabilities within fit_idx.
    fit_oof = _char_oof(urls, y, groups, fit_idx, seed)
    char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000,
                                      min_df=2, max_df=0.995, sublinear_tf=True, dtype=np.float32)
    char_fit = char_vectorizer.fit_transform(urls[fit_idx].tolist())
    char_fit_model = LogisticRegression(C=4.0, max_iter=500, solver="liblinear", random_state=seed)
    char_fit_model.fit(char_fit, y[fit_idx])
    char_select_matrix = char_vectorizer.transform(urls[select_idx].tolist())
    char_select = char_fit_model.predict_proba(char_select_matrix)[:, 1]

    # Select-only candidate trials. HistGradientBoosting and LightGBM consume
    # lexical plus OOF char probabilities; pure char LR is also a baseline.
    y_select = y[select_idx]
    trial_rows = []
    candidates: list[dict[str, Any]] = []
    # Candidate inputs are derived from each row's lexical URL only.
    lex_train = csr_matrix(lexical.iloc[fit_idx].to_numpy(dtype=np.float32))
    lex_select = csr_matrix(lexical.iloc[select_idx].to_numpy(dtype=np.float32))
    train_stacked = hstack([lex_train, csr_matrix(fit_oof.reshape(-1, 1), dtype=np.float32)], format="csr")
    select_stacked = hstack([lex_select, csr_matrix(char_select.reshape(-1, 1), dtype=np.float32)], format="csr")

    # Linear char baseline candidates.
    for c_value in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        model = LogisticRegression(C=c_value, max_iter=500, solver="liblinear", random_state=seed)
        # The vectorizer is fit on training domains only; this family has no
        # stack feature and uses a single train-fitted lexical vocabulary.
        model.fit(char_fit, y[fit_idx])
        p = model.predict_proba(char_select_matrix)[:, 1]
        m = _quick_metrics(y_select, p)
        timing = _latency_one(model, char_select_matrix)
        trial_rows.append({"model": "char_ngram_logistic", "trial": f"C={c_value}", "split": "select only",
                           "feature_set": "char_wb_3_5_url_only", **m,
                           "p50_latency_ms": timing[0], "p95_latency_ms": timing[1], "p99_latency_ms": timing[2]})
        candidates.append({"name": "char_ngram_logistic", "params": {"C": c_value}, "select_pr_auc": m["PR-AUC"],
                           "model": model, "kind": "char", "select_prob": p})

    stacked_specs: list[tuple[str, dict[str, Any]]] = []
    for leaves, l2, min_leaf, lr in itertools.product((7, 15, 31, 47), (0.1, 1.0, 5.0), (30, 80), (0.04, 0.08)):
        stacked_specs.append(("hist_gradient_stacked", {"max_iter": 100, "max_leaf_nodes": leaves,
                                                           "l2_regularization": l2, "min_samples_leaf": min_leaf,
                                                           "learning_rate": lr, "random_state": seed}))
    if LGBMClassifier is not None:
        for leaves, l2, child, lr in itertools.product((7, 15, 23, 31), (0.5, 2.0, 6.0), (30, 80), (0.03, 0.06)):
            stacked_specs.append(("lightgbm_stacked", {"n_estimators": 180, "num_leaves": leaves,
                                                         "reg_lambda": l2, "min_child_samples": child,
                                                         "learning_rate": lr, "n_jobs": -1,
                                                         "verbosity": -1, "random_state": seed}))
    else:
        trial_rows.append({"model": "lightgbm_stacked", "trial": "BLOCKED", "split": "not run",
                           "feature_set": "lexical+char OOF", "blocker": "LightGBM unavailable"})
    # Reduce Cartesian products to exactly 25 reproducible diverse trials/family.
    for family in ("hist_gradient_stacked", "lightgbm_stacked"):
        configs = [cfg for name, cfg in stacked_specs if name == family]
        rng = np.random.default_rng(seed + sum(map(ord, family)))
        chosen = [configs[i] for i in sorted(rng.choice(len(configs), size=min(25, len(configs)), replace=False))]
        for trial_no, params in enumerate(chosen, 1):
            if family == "hist_gradient_stacked": model = HistGradientBoostingClassifier(**params)
            else: model = LGBMClassifier(**params)
            # HGB requires dense arrays; LightGBM accepts CSR. Select rows use
            # a char estimator fitted solely on the inner train-domain subset.
            if family == "hist_gradient_stacked":
                model.fit(train_stacked.toarray(), y[fit_idx])
                p = model.predict_proba(select_stacked.toarray())[:, 1]
                timing = _latency_one(model, select_stacked, dense=True)
            else:
                model.fit(train_stacked, y[fit_idx])
                p = model.predict_proba(select_stacked)[:, 1]
                timing = _latency_one(model, select_stacked)
            m = _quick_metrics(y_select, p)
            trial_rows.append({"model": family, "trial": trial_no, "split": "select only",
                               "feature_set": "lexical+char_ngram_OOF_probability", **m,
                               "p50_latency_ms": timing[0], "p95_latency_ms": timing[1], "p99_latency_ms": timing[2]})
            candidates.append({"name": family, "params": params, "select_pr_auc": m["PR-AUC"],
                               "model": model, "kind": "stack", "select_prob": p})

    winner = max(candidates, key=lambda x: x["select_pr_auc"])
    # Refit the winning representation and estimator on the entire frozen
    # training-domain split only after validation selection is complete.
    final_char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000,
                                            min_df=2, max_df=0.995, sublinear_tf=True, dtype=np.float32)
    final_char_train = final_char_vectorizer.fit_transform(urls[train_idx].tolist())
    final_char_model = LogisticRegression(C=4.0, max_iter=500, solver="liblinear", random_state=seed)
    final_char_model.fit(final_char_train, y[train_idx])
    final_char_cal = final_char_model.predict_proba(final_char_vectorizer.transform(urls[cal_idx].tolist()))[:, 1]
    final_char_test = final_char_model.predict_proba(final_char_vectorizer.transform(urls[test_idx].tolist()))[:, 1]
    model = winner["model"]
    if winner["kind"] == "stack":
        full_train_oof = _char_oof(urls, y, groups, train_idx, seed + 101)
        full_lex_train = csr_matrix(lexical.iloc[train_idx].to_numpy(dtype=np.float32))
        final_train_stacked = hstack([full_lex_train, csr_matrix(full_train_oof.reshape(-1, 1), dtype=np.float32)], format="csr")
        final_model = (HistGradientBoostingClassifier(**winner["params"])
                       if winner["name"] == "hist_gradient_stacked" else LGBMClassifier(**winner["params"]))
        if winner["name"] == "hist_gradient_stacked":
            final_model.fit(final_train_stacked.toarray(), y[train_idx])
        else:
            final_model.fit(final_train_stacked, y[train_idx])
        calibration_input = hstack([csr_matrix(lexical.iloc[cal_idx].to_numpy(dtype=np.float32)),
                                    csr_matrix(final_char_cal.reshape(-1, 1), dtype=np.float32)], format="csr")
        test_input = hstack([csr_matrix(lexical.iloc[test_idx].to_numpy(dtype=np.float32)),
                             csr_matrix(final_char_test.reshape(-1, 1), dtype=np.float32)], format="csr")
        model = final_model
        cal_raw = model.predict_proba(calibration_input.toarray() if winner["name"] == "hist_gradient_stacked" else calibration_input)[:, 1]
        test_raw = model.predict_proba(test_input.toarray() if winner["name"] == "hist_gradient_stacked" else test_input)[:, 1]
    else:
        model = LogisticRegression(C=winner["params"]["C"], max_iter=500, solver="liblinear", random_state=seed)
        model.fit(final_char_train, y[train_idx])
        cal_raw = model.predict_proba(final_char_vectorizer.transform(urls[cal_idx].tolist()))[:, 1]
        test_raw = model.predict_proba(final_char_vectorizer.transform(urls[test_idx].tolist()))[:, 1]

    y_cal, y_test = y[cal_idx], y[test_idx]
    cal_fit_rel, threshold_rel = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 3).split(
        cal_idx, y_cal, groups[cal_idx]))
    method, _, quality = _calibrators(cal_raw[cal_fit_rel], y_cal[cal_fit_rel], cal_raw[threshold_rel], y_cal[threshold_rel])
    # Threshold is chosen on only the reserved calibration-domain half, never test.
    if method == "sigmoid":
        threshold_cal = LogisticRegression(max_iter=500, random_state=seed).fit(cal_raw[cal_fit_rel, None], y_cal[cal_fit_rel])
    else:
        threshold_cal = IsotonicRegression(out_of_bounds="clip").fit(cal_raw[cal_fit_rel], y_cal[cal_fit_rel])
    p_threshold = _apply_cal(method, threshold_cal, cal_raw[threshold_rel])
    t_f1, t_fpr = _thresholds(y_cal[threshold_rel], p_threshold)
    # Refit the selected calibration mapping on the full calibration split,
    # keeping the threshold frozen from the held-out calibration half.
    if method == "sigmoid":
        final_cal = LogisticRegression(max_iter=500, random_state=seed).fit(cal_raw[:, None], y_cal)
    else:
        final_cal = IsotonicRegression(out_of_bounds="clip").fit(cal_raw, y_cal)
    p_test = _apply_cal(method, final_cal, test_raw)
    latencies = []
    if winner["kind"] == "char":
        Xlat = final_char_vectorizer.transform(urls[test_idx[:1000]].tolist())
    else:
        Xlat = test_input[:1000]
    for i in range(min(1000, Xlat.shape[0])):
        start = time.perf_counter_ns()
        model.predict_proba(Xlat[i:i+1].toarray() if winner["name"] == "hist_gradient_stacked" else Xlat[i:i+1])
        latencies.append((time.perf_counter_ns() - start) / 1e6)
    latency = [float(np.percentile(latencies, q)) for q in (50, 95, 99)]
    test_metrics = {"F1_max_threshold": _operating_metrics(y_test, p_test, t_f1),
                    "FPR_le_0.002_threshold": _operating_metrics(y_test, p_test, t_fpr)}
    for key, values in test_metrics.items():
        values["threshold"] = t_f1 if key == "F1_max_threshold" else t_fpr
        values["p50_latency_ms"], values["p95_latency_ms"], values["p99_latency_ms"] = latency
    leaderboard = pd.DataFrame(trial_rows)
    final_rows = []
    for point, values in test_metrics.items():
        final_rows.append({"model": winner["name"], "trial": "winner", "split": "untouched domain-grouped test; evaluated once",
                           "feature_set": "lexical+char_ngram_OOF_probability" if winner["kind"] == "stack" else "char_wb_3_5_url_only",
                           "calibration": method, "operating_point": point, **values})
    leaderboard = pd.concat([leaderboard, pd.DataFrame(final_rows)], ignore_index=True, sort=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(output_dir / "quishing_leaderboard.csv", index=False)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = artifact_root / f"quishing_{run_id}"
    artifact_dir.mkdir(parents=True, exist_ok=False)
    bundle = {"run_id": run_id, "model_name": winner["name"], "feature_names": list(lexical.columns),
              "model": model, "calibration_method": method, "calibrator": final_cal,
              "threshold_f1": t_f1, "threshold_fpr_0_002": t_fpr,
              "char_vectorizer": final_char_vectorizer,
              "char_model": final_char_model,
              "stacked": winner["kind"] == "stack", "stack_family": winner["name"],
              "label_mapping": {"source_1_legitimate": 0, "source_0_phishing": 1}}
    joblib.dump(bundle, artifact_dir / "model.joblib", compress=3)
    report = {"run_id": run_id, "winner": winner["name"], "winner_select_pr_auc": winner["select_pr_auc"],
              "split": {name: {"rows": int(len(idx)), "domains": int(len(set(groups[idx])))} for name, idx in splits.items()},
              "select_domain_rows": int(len(select_idx)), "test_metrics": test_metrics,
              "calibration_method": method, "calibration_holdout_quality": quality,
              "threshold_calibration_f1": float(f1_score(y_cal[threshold_rel], p_threshold >= t_f1, zero_division=0)),
              "threshold_calibration_fpr": float(np.mean((y_cal[threshold_rel] == 0) & (p_threshold >= t_f1)) / max(np.mean(y_cal[threshold_rel] == 0), 1e-9)),
              "test_is_never_used_for_selection": True,
              "char_vectorizer": {"analyzer": "char_wb", "ngram_range": [3, 5], "max_features": 30000,
                                  "fit_scope": "training domains only", "stack_train_feature": "5-fold group OOF char probability"},
              "features": "URL lexical only + URL character n-grams; no HTML/DOM, FILENAME, URLSimilarityIndex or URL fetch",
              "test_only_synthetic_fixture_warning": "Generated fixtures are inert test inputs, not real-photo QR benchmark evidence."}
    (artifact_dir / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "quishing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"artifact_dir": str(artifact_dir), "leaderboard": str(output_dir / "quishing_leaderboard.csv"),
            "winner": winner["name"], "test_metrics": test_metrics, "thresholds": [t_f1, t_fpr]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("PhiUSIIL_Phishing_URL_Dataset.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--artifact-root", type=Path, default=Path("ml/artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run_push(args.dataset, args.output_dir, args.artifact_root, args.seed), indent=2))


if __name__ == "__main__":
    main()
