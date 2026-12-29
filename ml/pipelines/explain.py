"""Deterministic plain-language reason codes, user-relative anomaly signal, and risk policy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ThresholdPolicy:
    """Operating thresholds mapping calibrated `risk_score` in [0, 1] to band & action."""
    step_up_threshold: float   # >= step_up -> MEDIUM / STEP_UP
    hold_threshold: float      # >= hold    -> HIGH / HOLD
    reject_threshold: float    # >= reject  -> CRITICAL / REJECT

    def to_dict(self) -> dict[str, float]:
        return {
            "step_up_threshold": float(self.step_up_threshold),
            "hold_threshold": float(self.hold_threshold),
            "reject_threshold": float(self.reject_threshold),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ThresholdPolicy":
        return cls(
            step_up_threshold=float(data["step_up_threshold"]),
            hold_threshold=float(data["hold_threshold"]),
            reject_threshold=float(data["reject_threshold"]),
        )


def compute_behavioral_anomaly_score(features: Mapping[str, Any]) -> float:
    """Lightweight deterministic user-relative anomaly signal in [0, 1].

    Complements the calibrated ML probability without overriding it recklessly.
    """
    score = 0.0
    is_cold = float(features.get("is_cold_start", 0.0)) >= 0.5
    amt_ratio = float(features.get("amt_ratio_to_user_mean", 1.0))
    amt_z = float(features.get("amt_zscore_vs_user", 0.0))
    cnt_1h = float(features.get("cnt_1h", 0.0))
    cnt_24h = float(features.get("cnt_24h", 0.0))
    burst = float(features.get("velocity_burst_1h_vs_7d", 1.0))
    is_new_rec = float(features.get("is_new_recipient", 0.0)) >= 0.5
    is_new_dev = float(features.get("is_new_device", 0.0)) >= 0.5
    is_night = float(features.get("is_night_tx", 0.0)) >= 0.5
    tx_amt = float(features.get("tx_amount", 0.0))

    if not is_cold:
        if amt_ratio >= 5.0 or amt_z >= 4.0:
            score += 0.35
        elif amt_ratio >= 3.0 or amt_z >= 2.5:
            score += 0.20

    if cnt_1h >= 5 or burst >= 6.0:
        score += 0.25
    elif cnt_1h >= 3 or cnt_24h >= 10:
        score += 0.12

    if not is_cold and is_new_rec and is_new_dev:
        score += 0.25
    elif not is_cold and is_new_rec:
        score += 0.10
    elif not is_cold and is_new_dev:
        score += 0.10

    if is_night and tx_amt >= 250.0:
        score += 0.10

    if is_cold and tx_amt >= 500.0:
        score += 0.15

    return round(min(max(score, 0.0), 1.0), 6)


def map_score_to_decision(risk_score: float, policy: ThresholdPolicy) -> tuple[str, str]:
    """Map risk score in [0, 1] to (risk_band, recommended_action)."""
    s = min(max(float(risk_score), 0.0), 1.0)
    if s >= policy.reject_threshold:
        return "CRITICAL", "REJECT"
    if s >= policy.hold_threshold:
        return "HIGH", "HOLD"
    if s >= policy.step_up_threshold:
        return "MEDIUM", "STEP_UP"
    return "LOW", "APPROVE"


def generate_reason_codes(
    features: Mapping[str, Any],
    risk_score: float,
    policy: ThresholdPolicy,
    max_reasons: int = 5,
) -> list[dict[str, str]]:
    """Generate deterministic, plain-language reason codes ranked by severity.

    Explanations are decision-support evidence, never proof of wrongdoing.
    """
    reasons: list[tuple[int, dict[str, str]]] = []
    is_cold = float(features.get("is_cold_start", 0.0)) >= 0.5
    amt = float(features.get("tx_amount", 0.0))
    prior_mean = float(features.get("user_prior_amt_mean", amt))
    amt_ratio = float(features.get("amt_ratio_to_user_mean", 1.0))
    amt_z = float(features.get("amt_zscore_vs_user", 0.0))
    cnt_1h = int(round(float(features.get("cnt_1h", 0.0))))
    cnt_24h = int(round(float(features.get("cnt_24h", 0.0))))
    burst = float(features.get("velocity_burst_1h_vs_7d", 1.0))
    is_new_rec = float(features.get("is_new_recipient", 0.0)) >= 0.5
    is_new_dev = float(features.get("is_new_device", 0.0)) >= 0.5
    is_night = float(features.get("is_night_tx", 0.0)) >= 0.5
    gap_sec = float(features.get("time_since_last_tx_sec", 999999.0))

    if risk_score >= policy.reject_threshold:
        reasons.append((100, {
            "code": "CRITICAL_MODEL_RISK",
            "message": f"Estimated risk score ({risk_score:.2f}) exceeded the critical block threshold.",
        }))
    elif risk_score >= policy.hold_threshold:
        reasons.append((95, {
            "code": "HIGH_MODEL_RISK",
            "message": f"Estimated risk score ({risk_score:.2f}) exceeded the manual-review hold threshold.",
        }))
    elif risk_score >= policy.step_up_threshold:
        reasons.append((85, {
            "code": "ELEVATED_MODEL_RISK",
            "message": f"Estimated risk score ({risk_score:.2f}) triggered extra verification.",
        }))

    if not is_cold and (amt_ratio >= 3.0 or amt_z >= 2.5):
        reasons.append((90, {
            "code": "HIGH_AMOUNT_VS_USER_HISTORY",
            "message": (
                f"Amount ({amt:.2f}) is {amt_ratio:.1f}x higher than this user's "
                f"prior average ({prior_mean:.2f})."
            ),
        }))

    if cnt_1h >= 3 or burst >= 4.0:
        reasons.append((80, {
            "code": "BURST_VELOCITY_1H",
            "message": f"{cnt_1h} prior transactions occurred in the last hour.",
        }))
    elif cnt_24h >= 10:
        reasons.append((65, {
            "code": "HIGH_VELOCITY_24H",
            "message": f"{cnt_24h} prior transactions occurred in the last 24 hours.",
        }))

    if not is_cold and is_new_rec:
        reasons.append((70, {
            "code": "NEW_RECIPIENT",
            "message": "This recipient has not been seen in the user's prior history.",
        }))

    if not is_cold and is_new_dev:
        reasons.append((68, {
            "code": "NEW_DEVICE",
            "message": "This device has not been seen in the user's prior history.",
        }))

    if not is_cold and gap_sec <= 120.0:
        reasons.append((60, {
            "code": "RAPID_REPEAT_TXN",
            "message": f"Submitted only {int(round(gap_sec))} seconds after the user's previous transaction.",
        }))

    if is_night and amt >= 250.0:
        reasons.append((50, {
            "code": "OFF_HOURS_LARGE_AMOUNT",
            "message": f"Large transaction ({amt:.2f}) initiated during off-peak hours (22:00-06:00).",
        }))

    if is_cold:
        reasons.append((45, {
            "code": "COLD_START_USER",
            "message": "Limited or no prior user history; scored primarily using transaction signals.",
        }))

    if not reasons:
        reasons.append((10, {
            "code": "NORMAL_PATTERN",
            "message": "Transaction aligns with the model's lower-risk patterns and available user history.",
        }))

    reasons.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in reasons[:max_reasons]]
