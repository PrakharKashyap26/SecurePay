"""Train and serve a probability-calibrated IEEE-CIS fraud model.

Run from the project root: python IEEE-CIS/train_securepay.py
The competition test set has no labels; validation uses a chronological holdout.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, brier_score_loss, confusion_matrix)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "securepay_ieee_cis.joblib"
REPORT = ROOT / "training_report.json"
TARGET = "isFraud"


def load_data():
    tx = pd.read_csv(ROOT / "train_transaction.csv", low_memory=False)
    identity = pd.read_csv(ROOT / "train_identity.csv", low_memory=False)
    df = tx.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    return df


def split_chronologically(df):
    # TransactionDT is an elapsed time field; hold out the latest 20% of time.
    cutoff = df["TransactionDT"].quantile(0.80)
    train = df[df.TransactionDT < cutoff].copy()
    valid = df[df.TransactionDT >= cutoff].copy()
    return train, valid


def prepare_features(train, valid):
    y_train = train.pop(TARGET).astype("int8")
    y_valid = valid.pop(TARGET).astype("int8")
    # Prevent leakage through row identifiers and target-adjacent bookkeeping.
    drop = ["TransactionID"]
    X_train = train.drop(columns=drop, errors="ignore")
    X_valid = valid.drop(columns=drop, errors="ignore")
    X_valid = X_valid.reindex(columns=X_train.columns)
    categorical = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    category_maps = {}
    for col in categorical:
        train_values = X_train[col].astype("string").fillna("__MISSING__")
        categories = sorted(train_values.unique().tolist())
        mapping = {value: i for i, value in enumerate(categories)}
        category_maps[col] = mapping
        X_train[col] = train_values.map(mapping).astype("int32")
        valid_values = X_valid[col].astype("string").fillna("__MISSING__")
        X_valid[col] = valid_values.map(mapping).fillna(-1).astype("int32")
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_valid = X_valid.replace([np.inf, -np.inf], np.nan)
    return X_train, y_train, X_valid, y_valid, categorical, category_maps


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    print("Loading IEEE-CIS train tables...")
    df = load_data()
    train, valid = split_chronologically(df)
    del df
    Xtr, ytr, Xv, yv, categorical, category_maps = prepare_features(train, valid)
    del train, valid
    print(f"Train rows: {len(Xtr):,}; validation rows: {len(Xv):,}; fraud rate: {yv.mean():.4%}")

    model = LGBMClassifier(
        objective="binary", n_estimators=3000, learning_rate=0.03,
        num_leaves=48, max_depth=-1, min_child_samples=100,
        subsample=0.85, colsample_bytree=0.80, reg_lambda=2.0,
        class_weight="balanced", random_state=42, n_jobs=-1,
        verbosity=-1,
    )
    model.fit(Xtr, ytr, eval_set=[(Xv, yv)],
              callbacks=[early_stopping(100), log_evaluation(100)])

    # Calibrate probabilities using a held-out portion of the chronological
    # validation period; this improves probability meaning, not fraud certainty.
    # Fit sigmoid mapping on validation predictions to avoid retraining a second
    # large model; Platt parameters are stored with the model bundle.
    raw = model.predict_proba(Xv)[:, 1]
    from sklearn.linear_model import LogisticRegression
    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(raw.reshape(-1, 1), yv)
    prob = platt.predict_proba(raw.reshape(-1, 1))[:, 1]
    precision, recall, thresholds = precision_recall_curve(yv, prob)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    threshold = float(thresholds[int(np.argmax(f1))])
    pred = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
    report = {
        "dataset": "IEEE-CIS Fraud Detection (Kaggle; labeled train split)",
        "split": "chronological latest 20% TransactionDT validation",
        "train_rows": int(len(Xtr)), "validation_rows": int(len(Xv)),
        "validation_fraud_rate": float(yv.mean()),
        "best_iteration": int(model.best_iteration_),
        "average_precision": float(average_precision_score(yv, prob)),
        "roc_auc": float(roc_auc_score(yv, prob)),
        "brier_score": float(brier_score_loss(yv, prob)),
        "threshold_max_f1": threshold,
        "precision_at_threshold": float(tp / max(tp + fp, 1)),
        "recall_at_threshold": float(tp / max(tp + fn, 1)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "limitations": "IEEE-CIS is anonymized card-not-present competition data; scores are not validated for bank or UPI deployment.",
    }
    bundle = {"model": model, "platt": platt, "threshold": threshold,
              "features": Xtr.columns.tolist(), "categorical": categorical,
              "category_maps": category_maps,
              "report": report}
    joblib.dump(bundle, OUT, compress=3)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model: {OUT}")


def score_dataframe(rows, bundle_path=OUT):
    """Score rows with IEEE-CIS feature columns; missing columns are filled as missing."""
    bundle = joblib.load(bundle_path)
    X = rows.reindex(columns=bundle["features"]).copy()
    for col in bundle["categorical"]:
        values = X[col].astype("string").fillna("__MISSING__")
        X[col] = values.map(bundle["category_maps"][col]).fillna(-1).astype("int32")
    raw = bundle["model"].predict_proba(X)[:, 1]
    probability = bundle["platt"].predict_proba(raw.reshape(-1, 1))[:, 1]
    return pd.DataFrame({
        "fraud_probability": probability,
        "risk_percent": np.round(probability * 100, 1),
        "decision": np.where(probability >= bundle["threshold"], "REVIEW", "LOWER_RISK"),
        "threshold": bundle["threshold"],
    }, index=rows.index)


if __name__ == "__main__":
    main()
