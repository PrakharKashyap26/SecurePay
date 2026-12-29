package com.securepay.fraud;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.time.Duration;
import java.util.List;

/**
 * Typed HTTP client calling FastAPI POST /v1/score with short timeouts and fail-safe fallback.
 * Fail-safe guarantee: any timeout, error, or outage returns HOLD (never silent APPROVE).
 */
@Component
public class HttpFraudScoringClient implements FraudScoringClient {
    private static final Logger log = LoggerFactory.getLogger(HttpFraudScoringClient.class);

    private final RestClient restClient;
    private final String serviceToken;
    private final boolean enabled;

    public HttpFraudScoringClient(
            @Value("${securepay.fraud.url:http://127.0.0.1:8000}") String baseUrl,
            @Value("${securepay.fraud.connect-timeout-ms:200}") int connectTimeoutMs,
            @Value("${securepay.fraud.read-timeout-ms:500}") int readTimeoutMs,
            @Value("${securepay.fraud.token:}") String serviceToken,
            @Value("${securepay.fraud.enabled:true}") boolean enabled
    ) {
        this.serviceToken = serviceToken;
        this.enabled = enabled;
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(Duration.ofMillis(connectTimeoutMs));
        factory.setReadTimeout(Duration.ofMillis(readTimeoutMs));
        this.restClient = RestClient.builder()
                .baseUrl(baseUrl)
                .requestFactory(factory)
                .build();
    }

    @Override
    public FraudScoringDtos.ScoreResponse score(FraudScoringDtos.ScoreRequest request) {
        if (!enabled) {
            return fallback(request.request_id(), "ML_SERVICE_DISABLED",
                    "Fraud scoring service is disabled; held for manual verification.");
        }
        long start = System.nanoTime();
        try {
            RestClient.RequestBodySpec spec = restClient.post()
                    .uri("/v1/score")
                    .contentType(MediaType.APPLICATION_JSON)
                    .header("X-Idempotency-Key", request.request_id());
            if (serviceToken != null && !serviceToken.isBlank()) {
                spec = spec.header("X-Service-Auth", serviceToken);
            }
            FraudScoringDtos.ScoreResponse resp = spec
                    .body(request)
                    .retrieve()
                    .body(FraudScoringDtos.ScoreResponse.class);
            if (resp == null || resp.recommended_action() == null) {
                return fallback(request.request_id(), "ML_SERVICE_INVALID_RESPONSE",
                        "Fraud scoring service returned an empty response; held for review.");
            }
            return resp;
        } catch (Exception ex) {
            double latencyMs = (System.nanoTime() - start) / 1_000_000.0;
            log.warn("Fraud scoring service failed for request_id={} ({}ms): {}",
                    request.request_id(), String.format("%.1f", latencyMs), ex.getMessage());
            return new FraudScoringDtos.ScoreResponse(
                    request.request_id(),
                    1.0,
                    "HIGH",
                    "HOLD",
                    List.of(new FraudScoringDtos.ReasonCode(
                            "ML_SERVICE_TIMEOUT",
                            "Fraud scoring service unavailable or timed out; held safely without moving funds."
                    )),
                    "FALLBACK_UNAVAILABLE",
                    Math.round(latencyMs * 1000.0) / 1000.0
            );
        }
    }

    private FraudScoringDtos.ScoreResponse fallback(String requestId, String code, String message) {
        return new FraudScoringDtos.ScoreResponse(
                requestId,
                1.0,
                "HIGH",
                "HOLD",
                List.of(new FraudScoringDtos.ReasonCode(code, message)),
                "FALLBACK_UNAVAILABLE",
                0.0
        );
    }
}
