"""Pydantic schemas matching contracts/fraud_scoring_v1.schema.json."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


RiskBand = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
RecommendedAction = Literal["APPROVE", "STEP_UP", "HOLD", "REJECT"]


class RecentEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str | None = Field(default=None, min_length=1, max_length=128)
    timestamp_sec: float = Field(ge=0)
    amount: float = Field(ge=0)
    recipient_id: str | None = Field(default=None, max_length=128)
    device_id: str | None = Field(default=None, max_length=256)


class TransactionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    recipient_id: str | None = Field(default=None, max_length=128)
    timestamp_sec: float = Field(ge=0)
    amount: float = Field(gt=0)
    currency: str = Field(default="INR", min_length=3, max_length=8)
    product_cd: str | None = Field(default=None, max_length=32)
    card_network: str | None = Field(default=None, max_length=32)
    card_type: str | None = Field(default=None, max_length=32)
    addr1_missing: bool = False
    device_type: str | None = Field(default=None, max_length=64)
    device_id: str | None = Field(default=None, max_length=256)


class UserHistorySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prior_tx_count: int = Field(default=0, ge=0)
    cnt_1h: int = Field(default=0, ge=0)
    sum_1h: float = Field(default=0.0, ge=0)
    cnt_24h: int = Field(default=0, ge=0)
    sum_24h: float = Field(default=0.0, ge=0)
    cnt_7d: int = Field(default=0, ge=0)
    sum_7d: float = Field(default=0.0, ge=0)
    cnt_30d: int = Field(default=0, ge=0)
    sum_30d: float = Field(default=0.0, ge=0)
    prior_amt_mean: float | None = Field(default=None, ge=0)
    prior_amt_std: float | None = Field(default=None, ge=0)
    time_since_last_tx_sec: float | None = Field(default=None, ge=0)
    is_new_recipient: bool | None = None
    is_new_device: bool | None = None
    known_recipients: list[str] = Field(default_factory=list, max_length=200)
    known_devices: list[str] = Field(default_factory=list, max_length=100)
    unique_recipients_30d: int | None = Field(default=None, ge=0)
    unique_devices_30d: int | None = Field(default=None, ge=0)
    recent_events: list[RecentEvent] | None = Field(default=None, max_length=500)


class ReasonCode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)


class PaymentConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payee: str | None = Field(default=None, max_length=256)
    amount: str | float | None = Field(default=None)
    upi_id: str | None = Field(default=None, max_length=256)
    url: str | None = Field(default=None, max_length=4096)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    txn: TransactionPayload
    user_history_summary: UserHistorySummary
    url_to_assess: str | None = Field(default=None, max_length=4096)
    qr_payload: str | None = Field(default=None, max_length=4096)
    qr_image_base64: str | None = Field(default=None, max_length=5_600_000)
    confirmation: PaymentConfirmation | None = None
    fixture_mode: bool = False
    demo_scenario_percent: Literal[35, 55, 65, 75, 85] | None = None


class ScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_band: RiskBand
    recommended_action: RecommendedAction
    reason_codes: list[ReasonCode] = Field(min_length=1)
    model_version: str
    latency_ms: float = Field(ge=0.0)
    fixture_mode: bool = False
    demo_scenario_percent: Literal[35, 55, 65, 75, 85] | None = None


class AssessmentResponse(BaseModel):
    """Separate transaction and URL/QR evidence; the probabilities are never blended."""
    model_config = ConfigDict(populate_by_name=True)

    request_id: str
    fraud_probability_pct: float = Field(alias="fraudProbabilityPct", ge=0, le=100)
    risk_index: float = Field(alias="riskIndex", ge=0, le=100)
    model_reasons: list[ReasonCode] = Field(alias="modelReasons", min_length=1)
    url_phishing_probability_pct: float | None = Field(alias="urlPhishingProbabilityPct", ge=0, le=100)
    qr_status: Literal["NOT_PROVIDED", "DECODED_OK", "UNREADABLE", "INVALID_FILE", "MISMATCH"] = Field(alias="qrStatus")
    quishing_reasons: list[str] = Field(alias="quishingReasons")
    payload_mismatch: bool = Field(alias="payloadMismatch")
    mismatch_flags: dict[str, bool] = Field(alias="mismatchFlags")
    warnings: list[str]
    risk_band: RiskBand
    recommended_action: RecommendedAction
    model_version: str
    latency_ms: float = Field(ge=0)
    fixture_mode: bool = Field(alias="fixtureMode", default=False)
    demo_scenario_percent: Literal[35, 55, 65, 75, 85] | None = Field(alias="demoScenarioPercent", default=None)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None


class ModelMetadataResponse(BaseModel):
    model_version: str
    run_id: str
    selected_model: str
    calibration_method: str
    anomaly_blend_weight: float
    policy: dict[str, float]
    numeric_features: list[str]
    categorical_features: list[str]
