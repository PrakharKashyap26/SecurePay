"""FastAPI service, JSON Schema contract validation, determinism, and latency smoke tests."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

from fastapi.testclient import TestClient
import jsonschema
import pytest

from ml.service.app import DEFAULT_ARTIFACTS_ROOT, create_app, load_bundle

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "contracts" / "fraud_scoring_v1.schema.json"


def _load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _sample_request(req_id: str = "req-001") -> dict:
    return {
        "request_id": req_id,
        "txn": {
            "transaction_id": "tx-9001",
            "user_id": "u_1234_315",
            "recipient_id": "r_W_gmail.com",
            "timestamp_sec": 864000.0,
            "amount": 1250.0,
            "currency": "INR",
            "product_cd": "W",
            "card_network": "visa",
            "card_type": "debit",
            "addr1_missing": False,
            "device_type": "mobile",
            "device_id": "Pixel_9",
        },
        "user_history_summary": {
            "prior_tx_count": 12,
            "cnt_1h": 3,
            "sum_1h": 900.0,
            "cnt_24h": 5,
            "sum_24h": 1400.0,
            "cnt_7d": 9,
            "sum_7d": 2200.0,
            "cnt_30d": 12,
            "sum_30d": 3000.0,
            "prior_amt_mean": 250.0,
            "prior_amt_std": 80.0,
            "time_since_last_tx_sec": 95.0,
            "known_recipients": ["r_C_outlook.com"],
            "known_devices": ["Moto_G"],
            "unique_recipients_30d": 2,
            "unique_devices_30d": 1,
        },
    }


@pytest.fixture(scope="module")
def client() -> TestClient:
    latest_file = DEFAULT_ARTIFACTS_ROOT / "latest_run.txt"
    if not latest_file.exists():
        pytest.skip("No trained artifact found in ml/artifacts/latest_run.txt yet.")
    run_id = latest_file.read_text(encoding="utf-8").strip()
    run_dir = DEFAULT_ARTIFACTS_ROOT / run_id
    required = ("model.joblib", "preprocessor.joblib", "calibrator.joblib")
    if not all((run_dir / name).is_file() for name in required):
        pytest.skip("Ignored local transaction model weights are absent; run the documented training pipeline for artifact-backed service tests.")
    if not any((DEFAULT_ARTIFACTS_ROOT).glob("quishing_*/model.joblib")):
        pytest.skip("Ignored local URL model weights are absent; URL-model-backed service tests require the local quishing artifact.")
    bundle = load_bundle(DEFAULT_ARTIFACTS_ROOT)
    app = create_app(bundle)
    return TestClient(app)


def test_health_and_model_metadata(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["model_loaded"] is True
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]

    m = client.get("/v1/model")
    assert m.status_code == 200
    mb = m.json()
    assert mb["model_version"] == body["model_version"]
    assert "step_up_threshold" in mb["policy"]
    assert "hold_threshold" in mb["policy"]
    assert "reject_threshold" in mb["policy"]


def test_score_matches_json_schema_and_is_deterministic(client: TestClient) -> None:
    schema = _load_schema()
    req = _sample_request("req-det-1")
    jsonschema.validate(instance=req, schema=schema)

    r1 = client.post("/v1/score", json=req)
    r2 = client.post("/v1/score", json=req)
    assess = client.post("/v1/assess", json={**req, "url_to_assess": "https://secure-login.example.top"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert assess.status_code == 200

    b1, b2 = r1.json(), r2.json()
    jsonschema.validate(instance=assess.json(), schema=schema)
    jsonschema.validate(instance=b1, schema=schema)
    jsonschema.validate(instance=b2, schema=schema)

    # Determinism check (ignoring latency_ms)
    assert b1["risk_score"] == b2["risk_score"]
    assert b1["risk_band"] == b2["risk_band"]
    assert b1["recommended_action"] == b2["recommended_action"]
    assert b1["reason_codes"] == b2["reason_codes"]
    assert b1["model_version"] == b2["model_version"]
    assert b1["request_id"] == "req-det-1"
    assert assess.json()["fraudProbabilityPct"] == round(b1["risk_score"] * 100.0, 4)
    assert assess.json()["riskIndex"] == round(b1["risk_score"] * 100.0, 2)
    assert assess.json()["urlPhishingProbabilityPct"] is not None
    assert assess.json()["qrStatus"] == "NOT_PROVIDED"
    assert assess.json()["recommended_action"] == b1["recommended_action"]
    assert any("not averaged" in warning for warning in assess.json()["warnings"])

    # Expected behavioral reason codes for spike + velocity + new rec/device
    codes = {rc["code"] for rc in b1["reason_codes"]}
    assert "HIGH_AMOUNT_VS_USER_HISTORY" in codes
    assert "BURST_VELOCITY_1H" in codes


def test_invalid_payload_rejected_with_422(client: TestClient) -> None:
    bad = _sample_request("req-bad")
    bad["txn"]["amount"] = -50.0  # violates gt=0
    r = client.post("/v1/score", json=bad)
    assert r.status_code == 422

    extra = _sample_request("req-extra")
    extra["unexpected_field"] = "nope"  # violates additionalProperties=false
    r2 = client.post("/v1/score", json=extra)
    assert r2.status_code == 422


def test_assess_keeps_qr_payload_mismatch_separate_from_transaction_score(client: TestClient) -> None:
    req = _sample_request("req-qr-separate")
    req["qr_payload"] = "upi://pay?pa=merchant%40upi&pn=Shop&am=99&cu=INR"
    req["confirmation"] = {"payee": "Different Shop", "amount": "99", "upi_id": "merchant@upi"}
    assessed = client.post("/v1/assess", json=req)
    baseline = client.post("/v1/score", json=_sample_request("req-qr-baseline"))
    assert assessed.status_code == 200
    body = assessed.json()
    assert body["qrStatus"] == "MISMATCH"
    assert body["payloadMismatch"] is True
    assert body["mismatchFlags"]["payee"] is True
    assert body["urlPhishingProbabilityPct"] is None
    assert body["fraudProbabilityPct"] == round(baseline.json()["risk_score"] * 100.0, 4)
    assert body["recommended_action"] == baseline.json()["recommended_action"]


def test_latency_smoke_under_budget(client: TestClient) -> None:
    req = _sample_request("req-lat")
    # Warm-up call
    assert client.post("/v1/score", json=req).status_code == 200
    samples = []
    for i in range(10):
        req["request_id"] = f"req-lat-{i}"
        t0 = time.perf_counter()
        resp = client.post("/v1/score", json=req)
        assert resp.status_code == 200
        samples.append((time.perf_counter() - t0) * 1000.0)
    median_ms = sorted(samples)[len(samples) // 2]
    assert median_ms < 250.0, f"Median single-event scoring latency too high: {median_ms:.1f} ms"


def test_fixture_mode_is_explicit_deterministic_and_does_not_require_model() -> None:
    fixture_client = TestClient(create_app(bundle=None, quishing_bundle=None))
    req = _sample_request("fixture-demo")
    req.update(fixture_mode=True, demo_scenario_percent=65)
    scored = fixture_client.post("/v1/score", json=req)
    assessed = fixture_client.post("/v1/assess", json=req)
    assert scored.status_code == 200
    assert scored.json()["risk_score"] == 0.65
    assert scored.json()["model_version"] == "DEMO_FIXTURE_ONLY"
    assert scored.json()["fixture_mode"] is True
    assert assessed.status_code == 200
    assert assessed.json()["fraudProbabilityPct"] == 65.0
    assert assessed.json()["fixtureMode"] is True
    assert assessed.json()["urlPhishingProbabilityPct"] is None
    invalid = fixture_client.post("/v1/score", json={**req, "demo_scenario_percent": 66})
    assert invalid.status_code == 422
    normal = fixture_client.post("/v1/score", json={**req, "fixture_mode": False, "demo_scenario_percent": None})
    latest = DEFAULT_ARTIFACTS_ROOT / "latest_run.txt"
    has_model = latest.exists() and (DEFAULT_ARTIFACTS_ROOT / latest.read_text(encoding="utf-8").strip() / "model.joblib").is_file()
    if has_model:
        assert normal.status_code == 200
        assert normal.json()["model_version"] != "DEMO_FIXTURE_ONLY"
    else:
        assert normal.status_code == 503


def test_service_imports_when_lightgbm_is_unavailable() -> None:
    code = r'''
import importlib.abc
import sys
class BlockLightGBM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "lightgbm" or fullname.startswith("lightgbm."):
            raise ModuleNotFoundError("LightGBM intentionally blocked by optional-dependency test")
        return None
sys.meta_path.insert(0, BlockLightGBM())
import ml.service.app
from ml.pipelines import train
assert train.LGBMClassifier is None
assert train.early_stopping is None
'''
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
