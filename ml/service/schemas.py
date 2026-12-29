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


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    txn: TransactionPayload
    user_history_summary: UserHistorySummary


class ScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_band: RiskBand
    recommended_action: RecommendedAction
    reason_codes: list[ReasonCode] = Field(min_length=1)
    model_version: str
    latency_ms: float = Field(ge=0.0)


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
