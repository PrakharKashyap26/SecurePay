package com.securepay.fraud;

/** Authoritative server-side decision bands; interval boundaries are half-open. */
public final class RiskPolicy {
    private RiskPolicy() {}

    public static Decision decide(double score) {
        if (!Double.isFinite(score) || score < 0.0 || score > 1.0) {
            throw new IllegalArgumentException("Risk score must be in [0,1].");
        }
        if (score < 0.40) return new Decision("APPROVED", "APPROVED", "LOW");
        if (score < 0.60) return new Decision("CONFIRMATION_REQUIRED", "CONFIRMATION_REQUIRED", "MEDIUM");
        if (score < 0.80) return new Decision("OTP_REQUIRED", "OTP_REQUIRED", "HIGH");
        return new Decision("REJECTED", "REJECTED", "CRITICAL");
    }

    public record Decision(String status, String action, String band) {}
}
