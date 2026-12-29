package com.securepay.fraud;

import jakarta.persistence.*;
import java.time.Instant;

@Entity
@Table(name = "fraud_assessments")
public class FraudAssessment {
    @Id
    public String id;

    @Column(nullable = false)
    public String paymentId;

    @Column(nullable = false, unique = true)
    public String requestId;

    @Column(nullable = false)
    public double riskScore;

    @Column(nullable = false)
    public String riskBand;

    @Column(nullable = false)
    public String recommendedAction;

    @Column(nullable = false, length = 4000)
    public String reasonCodesJson;

    @Column(nullable = false)
    public String modelVersion;

    @Column(nullable = false)
    public double latencyMs;

    @Column(nullable = false)
    public String reviewStatus; // NONE, PENDING, APPROVED, REJECTED

    public String reviewedBy;
    public String reviewNote;
    public Instant reviewedAt;

    @Column(nullable = false)
    public Instant createdAt;

    protected FraudAssessment() {}

    public FraudAssessment(
            String id,
            String paymentId,
            String requestId,
            double riskScore,
            String riskBand,
            String recommendedAction,
            String reasonCodesJson,
            String modelVersion,
            double latencyMs,
            String reviewStatus,
            Instant createdAt
    ) {
        this.id = id;
        this.paymentId = paymentId;
        this.requestId = requestId;
        this.riskScore = riskScore;
        this.riskBand = riskBand;
        this.recommendedAction = recommendedAction;
        this.reasonCodesJson = reasonCodesJson;
        this.modelVersion = modelVersion;
        this.latencyMs = latencyMs;
        this.reviewStatus = reviewStatus;
        this.createdAt = createdAt;
    }
}
