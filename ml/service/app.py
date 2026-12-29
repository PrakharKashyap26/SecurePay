"""FastAPI stateless fraud-scoring service for SecurePay.

Run locally:
    uvicorn ml.service.app:app --host 127.0.0.1 --port 8000

Environment variable:
    SECUREPAY_ARTIFACTS_DIR: root directory containing `<run_id>/` and `latest_run.txt`
    SECUREPAY_RUN_ID: optional explicit run_id override
"""
from __future__ import annotations

from dataclasses import dataclass
import base64
import binascii
import json
import os
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd

from ml.features.behavioral import build_online_features
from ml.pipelines.explain import (
    ThresholdPolicy,
    compute_behavioral_anomaly_score,
    generate_reason_codes,
    map_score_to_decision,
)
from ml.pipelines.train import _apply_calibrator
from ml.quishing.qr_parser import parse_payment_payload, parse_qr_image
from ml.quishing.url_model import score_url
from ml.service.schemas import (
    AssessmentResponse,
    HealthResponse,
    ModelMetadataResponse,
    ReasonCode,
    ScoreRequest,
    ScoreResponse,
)

DEFAULT_ARTIFACTS_ROOT = Path(__file__).resolve().parents[1] / "artifacts"


@dataclass
class LoadedBundle:
    run_id: str
    model_version: str
    selected_model: str
    calibration_method: str
    anomaly_blend_weight: float
    policy: ThresholdPolicy
    numeric_features: list[str]
    categorical_features: list[str]
    model: Any
    preprocessor: Any
    calibrator: Any


def load_bundle(artifacts_root: Path | None = None, run_id: str | None = None) -> LoadedBundle:
    # Priority 1: explicit SECUREPAY_MODEL_DIR pointing straight to an artifact run directory
    env_model_dir = os.environ.get("SECUREPAY_MODEL_DIR")
    if env_model_dir and run_id is None and artifacts_root is None:
        run_dir = Path(env_model_dir)
        if not run_dir.exists():
            raise FileNotFoundError(f"SECUREPAY_MODEL_DIR does not exist: {run_dir}")
    else:
        root = Path(os.environ.get("SECUREPAY_ARTIFACTS_DIR", str(artifacts_root or DEFAULT_ARTIFACTS_ROOT)))
        rid = run_id or os.environ.get("SECUREPAY_RUN_ID")
        if not rid:
            latest_file = root / "latest_run.txt"
            if not latest_file.exists():
                raise FileNotFoundError(f"No latest_run.txt found in {root}. Train the model first.")
            rid = latest_file.read_text(encoding="utf-8").strip()
        run_dir = root / rid
        if not run_dir.exists():
            raise FileNotFoundError(f"Artifact directory not found: {run_dir}")

    cfg = json.loads((run_dir / "threshold_config.json").read_text(encoding="utf-8"))
    model = joblib.load(run_dir / "model.joblib")
    preprocessor = joblib.load(run_dir / "preprocessor.joblib")
    cal_obj = joblib.load(run_dir / "calibrator.joblib")

    return LoadedBundle(
        run_id=cfg["run_id"],
        model_version=cfg["model_version"],
        selected_model=cfg["selected_model"],
        calibration_method=cal_obj["method"],
        anomaly_blend_weight=float(cfg["anomaly_blend_weight"]),
        policy=ThresholdPolicy.from_dict(cfg["policy"]),
        numeric_features=list(cfg["numeric_features"]),
        categorical_features=list(cfg["categorical_features"]),
        model=model,
        preprocessor=preprocessor,
        calibrator=cal_obj["calibrator"],
    )


def create_app(bundle: LoadedBundle | None = None, quishing_bundle: dict[str, Any] | None = None) -> FastAPI:
    app = FastAPI(
        title="SecurePay Fraud Scoring Service",
        version="1.0.0",
        description="Stateless, leakage-safe fraud risk scoring API returning calibrated risk evidence and plain-language reason codes.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8080", "http://localhost:8080"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    state: dict[str, Any] = {"bundle": bundle, "quishing_bundle": quishing_bundle}

    def _get_bundle() -> LoadedBundle:
        b = state["bundle"]
        if b is None:
            try:
                b = load_bundle()
                state["bundle"] = b
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Fraud model artifact not loaded. Caller must apply safe fallback (HOLD).",
                ) from exc
        return b

    def _get_quishing_bundle() -> dict[str, Any] | None:
        b = state["quishing_bundle"]
        if b is not None:
            return b
        candidates = sorted((DEFAULT_ARTIFACTS_ROOT).glob("quishing_*/model.joblib"))
        if not candidates:
            return None
        # This is a local artifact created by ml.quishing.url_model, not an
        # external pickle/dataset. Do not point this loader at user archives.
        b = joblib.load(candidates[-1])
        state["quishing_bundle"] = b
        return b

    @app.get("/health", response_model=HealthResponse)
    @app.get("/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        b = state["bundle"]
        if b is None:
            try:
                b = load_bundle()
                state["bundle"] = b
            except FileNotFoundError:
                return HealthResponse(status="degraded", model_loaded=False, model_version=None)
        return HealthResponse(status="ok", model_loaded=True, model_version=b.model_version)

    @app.get("/ready", response_model=HealthResponse)
    def ready() -> HealthResponse:
        """Readiness probe: unlike health, return 503 when inference is unavailable."""
        result = health()
        if not result.model_loaded:
            raise HTTPException(status_code=503, detail="Model artifact is not ready")
        return result

    @app.get("/v1/model", response_model=ModelMetadataResponse)
    def model_metadata() -> ModelMetadataResponse:
        b = _get_bundle()
        return ModelMetadataResponse(
            model_version=b.model_version,
            run_id=b.run_id,
            selected_model=b.selected_model,
            calibration_method=b.calibration_method,
            anomaly_blend_weight=b.anomaly_blend_weight,
            policy=b.policy.to_dict(),
            numeric_features=b.numeric_features,
            categorical_features=b.categorical_features,
        )

    @app.post("/v1/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        t0 = time.perf_counter()
        if request.fixture_mode:
            if request.demo_scenario_percent not in {35, 55, 65, 75, 85}:
                raise HTTPException(status_code=422, detail="fixture_mode requires demo_scenario_percent 35, 55, 65, 75, or 85")
            pct = request.demo_scenario_percent
            bands = {35: ("LOW", "APPROVE"), 55: ("MEDIUM", "STEP_UP"),
                     65: ("HIGH", "HOLD"), 75: ("HIGH", "HOLD"), 85: ("CRITICAL", "REJECT")}
            band, action = bands[pct]
            return ScoreResponse(
                request_id=request.request_id, risk_score=pct / 100.0, risk_band=band,
                recommended_action=action,
                reason_codes=[ReasonCode(code="DEMO_FIXTURE_ONLY", message=f"Deterministic {pct}% policy walkthrough; not a model inference or benchmark result.")],
                model_version="DEMO_FIXTURE_ONLY", latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                fixture_mode=True, demo_scenario_percent=pct,
            )
        if request.demo_scenario_percent is not None:
            raise HTTPException(status_code=422, detail="demo_scenario_percent requires fixture_mode=true")
        b = _get_bundle()

        txn_dict = request.txn.model_dump()
        hist_dict = request.user_history_summary.model_dump()
        feats = build_online_features(txn_dict, hist_dict)

        cols = b.numeric_features + b.categorical_features
        row_df = pd.DataFrame([{c: feats.get(c) for c in cols}])
        X = b.preprocessor.transform(row_df)

        raw_prob = float(b.model.predict_proba(X)[0, 1])
        cal_prob = float(_apply_calibrator(b.calibration_method, b.calibrator, np.array([raw_prob]))[0])
        anom_score = compute_behavioral_anomaly_score(feats)

        w = b.anomaly_blend_weight
        risk_score = float(np.clip((1.0 - w) * cal_prob + w * anom_score, 0.0, 1.0))

        risk_band, action = map_score_to_decision(risk_score, b.policy)
        reasons_raw = generate_reason_codes(feats, risk_score, b.policy)
        reason_codes = [ReasonCode(**r) for r in reasons_raw]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return ScoreResponse(
            request_id=request.request_id,
            risk_score=round(risk_score, 6),
            risk_band=risk_band,
            recommended_action=action,
            reason_codes=reason_codes,
            model_version=b.model_version,
            latency_ms=latency_ms,
        )

    @app.post("/v1/assess", response_model=AssessmentResponse, response_model_by_alias=True)
    def assess(request: ScoreRequest) -> AssessmentResponse:
        t0 = time.perf_counter()
        transaction = score(request)
        confirmation = request.confirmation.model_dump(exclude_none=True) if request.confirmation else None
        qr_result: dict[str, Any] = {"qrStatus": "NOT_PROVIDED", "decoded": False,
                                     "payloadMismatch": False, "mismatchFlags": {},
                                     "quishingReasons": [], "payment": {}}
        if request.qr_image_base64 is not None:
            try:
                encoded = request.qr_image_base64
                request.qr_image_base64 = None
                if len(encoded) > 5_600_000:
                    raise ValueError("encoded image exceeds the request limit")
                image_bytes = base64.b64decode(encoded, validate=True)
                del encoded
                qr_result = parse_qr_image(image_bytes, confirmation)
                del image_bytes
            except (ValueError, binascii.Error):
                request.qr_image_base64 = None
                qr_result = {"qrStatus": "INVALID_FILE", "decoded": False,
                             "payloadMismatch": False, "mismatchFlags": {},
                             "quishingReasons": ["QR image encoding is invalid or too large."], "payment": {}}
        elif request.qr_payload is not None:
            qr_result = parse_payment_payload(request.qr_payload, confirmation)

        target_url = request.url_to_assess
        if not target_url and qr_result.get("decodedPayload", "").casefold().startswith(("http://", "https://")):
            target_url = qr_result["decodedPayload"]
        if not target_url and request.qr_payload and request.qr_payload.casefold().startswith(("http://", "https://")):
            target_url = request.qr_payload

        qreasons = list(qr_result.get("quishingReasons", []))
        phishing_pct = None
        warnings: list[str] = []
        if qr_result.get("qrStatus") == "UNREADABLE":
            warnings.append("QR image was not decoded locally; verify the payload or install the optional OpenCV decoder.")
        elif qr_result.get("qrStatus") == "INVALID_FILE":
            warnings.append("QR image was rejected by local file/type/size/dimension validation.")
        if target_url:
            details = parse_payment_payload(target_url, confirmation)
            if request.url_to_assess:
                qreasons.extend(details.get("quishingReasons", []))
            qbundle = _get_quishing_bundle()
            if qbundle is None:
                warnings.append("URL phishing model is not loaded; no URL probability was produced.")
            else:
                phishing_pct = score_url(qbundle, target_url)["urlPhishingProbabilityPct"]
                if qbundle.get("calibration_method") == "riskIndex":
                    warnings.append("Calibration was unavailable; the URL estimate is an uncalibrated riskIndex.")
        if phishing_pct is not None:
            warnings.append("Transaction fraud and URL phishing probabilities are separate model outputs; they are not averaged.")
        return AssessmentResponse(
            request_id=transaction.request_id,
            fraud_probability_pct=round(transaction.risk_score * 100.0, 4),
            risk_index=round(transaction.risk_score * 100.0, 2),
            model_reasons=transaction.reason_codes,
            url_phishing_probability_pct=phishing_pct,
            qr_status=qr_result.get("qrStatus", "NOT_PROVIDED"),
            quishing_reasons=list(dict.fromkeys(qreasons)),
            payload_mismatch=bool(qr_result.get("payloadMismatch", False)),
            mismatch_flags=qr_result.get("mismatchFlags", {}),
            warnings=warnings,
            risk_band=transaction.risk_band,
            recommended_action=transaction.recommended_action,
            model_version=transaction.model_version,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            fixture_mode=transaction.fixture_mode,
            demo_scenario_percent=transaction.demo_scenario_percent,
        )

    return app


app = create_app()
