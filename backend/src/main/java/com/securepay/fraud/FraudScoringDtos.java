package com.securepay.fraud;

import java.util.List;

/**
 * Typed Java DTOs strictly matching contracts/fraud_scoring_v1.schema.json.
 */
public final class FraudScoringDtos {
    private FraudScoringDtos() {}

    public record TransactionPayload(
            String transaction_id,
            String user_id,
            String recipient_id,
            double timestamp_sec,
            double amount,
            String currency,
            String product_cd,
            String card_network,
            String card_type,
            boolean addr1_missing,
            String device_type,
            String device_id
    ) {}

    public record UserHistorySummary(
            int prior_tx_count,
            int cnt_1h,
            double sum_1h,
            int cnt_24h,
            double sum_24h,
            int cnt_7d,
            double sum_7d,
            int cnt_30d,
            double sum_30d,
            Double prior_amt_mean,
            Double prior_amt_std,
            Double time_since_last_tx_sec,
            Boolean is_new_recipient,
            Boolean is_new_device,
            List<String> known_recipients,
            List<String> known_devices,
            Integer unique_recipients_30d,
            Integer unique_devices_30d
    ) {}

    public record ScoreRequest(
            String request_id,
            TransactionPayload txn,
            UserHistorySummary user_history_summary,
            boolean fixture_mode,
            Integer demo_scenario_percent
    ) {
        public ScoreRequest(String requestId, TransactionPayload txn, UserHistorySummary history) {
            this(requestId, txn, history, false, null);
        }
    }

    public record ReasonCode(String code, String message) {}

    public record ScoreResponse(
            String request_id,
            double risk_score,
            String risk_band,
            String recommended_action,
            List<ReasonCode> reason_codes,
            String model_version,
            double latency_ms,
            boolean fixture_mode,
            Integer demo_scenario_percent
    ) {
        public ScoreResponse(String requestId, double risk, String band, String action,
                             List<ReasonCode> reasons, String version, double latency) {
            this(requestId, risk, band, action, reasons, version, latency, false, null);
        }
    }
}
