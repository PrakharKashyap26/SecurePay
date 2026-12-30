package com.securepay.payment;

import jakarta.persistence.*;
import java.math.BigDecimal;
import java.time.Instant;

@Entity
@Table(name = "wallet_payments")
public class WalletPayment {
    @Id
    public String id;

    @Column(nullable = false)
    public String accountReference;

    @Column(nullable = false)
    public String beneficiaryReference;

    @Column(nullable = false)
    public String beneficiaryName;

    @Column(nullable = false, precision = 19, scale = 2)
    public BigDecimal amount;

    @Column(nullable = false)
    public Instant createdAt;

    @Column(nullable = false)
    public String status = "COMPLETED"; // COMPLETED, STEP_UP_REQUIRED, ON_HOLD, REJECTED

    @Column(unique = true)
    public String idempotencyKey;

    public String riskBand;
    public String recommendedAction;
    public String modelVersion;
    @Column(nullable = false) public double riskScore = 0.0;

    protected WalletPayment() {}

    public WalletPayment(String id, String account, String beneficiary, String name, BigDecimal amount, Instant createdAt) {
        this(id, account, beneficiary, name, amount, createdAt, "COMPLETED", null, "LOW", "APPROVE", null);
    }

    public WalletPayment(
            String id,
            String account,
            String beneficiary,
            String name,
            BigDecimal amount,
            Instant createdAt,
            String status,
            String idempotencyKey,
            String riskBand,
            String recommendedAction,
            String modelVersion
    ) {
        this.id = id;
        this.accountReference = account;
        this.beneficiaryReference = beneficiary;
        this.beneficiaryName = name;
        this.amount = amount;
        this.createdAt = createdAt;
        this.status = status;
        this.idempotencyKey = idempotencyKey;
        this.riskBand = riskBand;
        this.recommendedAction = recommendedAction;
        this.modelVersion = modelVersion;
    }
}
