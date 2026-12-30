package com.securepay.demo;

import com.securepay.account.*;
import com.securepay.beneficiary.*;
import com.securepay.fraud.*;
import com.securepay.notification.*;
import com.securepay.payment.*;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.transaction.PlatformTransactionManager;

import java.math.BigDecimal;
import java.time.Duration;
import java.time.Instant;
import java.util.*;
import java.util.stream.Collectors;

@Service
public class DemoWalletService {
    private final WalletAccountRepository accounts;
    private final BeneficiaryRepository beneficiaries;
    private final WalletPaymentRepository payments;
    private final WalletNotificationRepository notifications;
    private final FraudScoringClient fraudClient;
    private final FraudAssessmentRepository assessments;
    private final AuditLogRepository auditLogs;
    private final TransactionTemplate transactionTemplate;

    // Backward-compatible constructor for existing unit tests (bypasses external fraud scoring)
    public DemoWalletService(
            WalletAccountRepository accounts,
            BeneficiaryRepository beneficiaries,
            WalletPaymentRepository payments,
            WalletNotificationRepository notifications
    ) {
        this(accounts, beneficiaries, payments, notifications, null, null, null, null);
    }

    // Compatibility constructor used by existing fraud-service unit tests.
    public DemoWalletService(WalletAccountRepository accounts, BeneficiaryRepository beneficiaries,
                             WalletPaymentRepository payments, WalletNotificationRepository notifications,
                             FraudScoringClient fraudClient, FraudAssessmentRepository assessments,
                             AuditLogRepository auditLogs) {
        this(accounts, beneficiaries, payments, notifications, fraudClient, assessments, auditLogs, null);
    }

    @Autowired
    public DemoWalletService(
            WalletAccountRepository accounts,
            BeneficiaryRepository beneficiaries,
            WalletPaymentRepository payments,
            WalletNotificationRepository notifications,
            FraudScoringClient fraudClient,
            FraudAssessmentRepository assessments,
            AuditLogRepository auditLogs,
            PlatformTransactionManager transactionManager
    ) {
        this.accounts = accounts;
        this.beneficiaries = beneficiaries;
        this.payments = payments;
        this.notifications = notifications;
        this.fraudClient = fraudClient;
        this.assessments = assessments;
        this.auditLogs = auditLogs;
        this.transactionTemplate = transactionManager == null ? null : new TransactionTemplate(transactionManager);
    }

    public WalletPayment pay(String accountRef, String beneficiaryRef, BigDecimal rawAmount) {
        return pay(accountRef, beneficiaryRef, rawAmount, null, null, null, false, null);
    }

    public WalletPayment pay(String accountRef, String beneficiaryRef, BigDecimal rawAmount,
                             String idempotencyKey, String deviceId, String productCd) {
        return pay(accountRef, beneficiaryRef, rawAmount, idempotencyKey, deviceId, productCd, false, null);
    }

    /** Scores before entering the ledger transaction; finalization rechecks idempotency under lock. */
    public WalletPayment pay(String accountRef, String beneficiaryRef, BigDecimal rawAmount,
                             String idempotencyKey, String deviceId, String productCd,
                             boolean fixtureMode, Integer scenarioPercent) {
        BigDecimal amount = PaymentAmounts.normalize(rawAmount);
        if (accountRef == null || beneficiaryRef == null) throw new IllegalArgumentException("Select an account and beneficiary.");
        String cleanKey = (idempotencyKey == null || idempotencyKey.isBlank()) ? null : idempotencyKey.trim();
        WalletPayment replay = matchingReplay(cleanKey, accountRef, beneficiaryRef, amount);
        if (replay != null) return replay;
        Instant now = Instant.now();
        String id = "TX" + UUID.randomUUID();
        String requestId = cleanKey != null ? cleanKey : "REQ-" + id;
        FraudScoringDtos.ScoreResponse decision = null;
        if (fraudClient != null) {
            if (fixtureMode && (scenarioPercent == null || !List.of(35, 55, 65, 75, 85).contains(scenarioPercent))) throw new IllegalArgumentException("Fixture scenario must be one of 35, 55, 65, 75, or 85.");
            FraudScoringDtos.UserHistorySummary history = buildPastOnlyHistory(accountRef, beneficiaryRef, now);
            FraudScoringDtos.TransactionPayload txnPayload = new FraudScoringDtos.TransactionPayload(id, accountRef, beneficiaryRef,
                    now.getEpochSecond() + now.getNano() / 1_000_000_000.0, amount.doubleValue(), "INR",
                    (productCd == null || productCd.isBlank()) ? "W" : productCd, "visa", "debit", false, "mobile",
                    (deviceId == null || deviceId.isBlank()) ? "dev_" + accountRef : deviceId);
            decision = fraudClient.score(new FraudScoringDtos.ScoreRequest(requestId, txnPayload, history, fixtureMode, scenarioPercent));
        }
        final FraudScoringDtos.ScoreResponse scored = decision;
        java.util.function.Supplier<WalletPayment> work = () -> finalizePayment(accountRef, beneficiaryRef, amount, cleanKey, id, requestId, now, scored);
        return transactionTemplate == null ? work.get() : transactionTemplate.execute(tx -> work.get());
    }

    private WalletPayment finalizePayment(String accountRef, String beneficiaryRef, BigDecimal amount,
                                          String cleanKey, String id, String requestId, Instant now,
                                          FraudScoringDtos.ScoreResponse decision) {
        if (cleanKey != null) {
            Optional<WalletPayment> existing = payments.findByIdempotencyKey(cleanKey);
            if (existing.isPresent()) {
                WalletPayment original = existing.get();
                if (!original.accountReference.equals(accountRef) || !original.beneficiaryReference.equals(beneficiaryRef) || original.amount.compareTo(amount) != 0)
                    throw new IdempotencyConflictException("Idempotency key was already used for a different payment request.");
                return original;
            }
        }
        WalletAccount account = accounts.findForUpdate(accountRef).orElseThrow(() -> new IllegalArgumentException("Account not found."));
        WalletPayment afterAccountLock = matchingReplay(cleanKey, accountRef, beneficiaryRef, amount);
        if (afterAccountLock != null) return afterAccountLock;
        Beneficiary beneficiary = beneficiaries.findForUpdate(beneficiaryRef).orElseThrow(() -> new IllegalArgumentException("Beneficiary not found."));
        if (account.balance.compareTo(amount) < 0) throw new IllegalArgumentException("Insufficient funds.");
        double score = decision == null ? 0.0 : decision.risk_score();
        RiskPolicy.Decision policy = RiskPolicy.decide(score);
        String status = "APPROVED".equals(policy.status()) ? "COMPLETED" : policy.status();
        String action = policy.action(), riskBand = policy.band();
        String modelVersion = decision == null ? "LEGACY_BYPASS" : decision.model_version();
        String reviewStatus = "NONE";
        String noticeMsg;
        if ("COMPLETED".equals(status)) {
            account.balance = PaymentAmounts.subtract(account.balance, amount); beneficiary.receivedBalance = beneficiary.receivedBalance.add(amount);
            accounts.save(account); beneficiaries.save(beneficiary); noticeMsg = "Payment recorded for " + beneficiary.name;
        } else if ("CONFIRMATION_REQUIRED".equals(status)) noticeMsg = "Payment to " + beneficiary.name + " needs explicit confirmation. No funds moved.";
        else if ("OTP_REQUIRED".equals(status)) noticeMsg = "Payment to " + beneficiary.name + " requires email OTP verification. No funds moved.";
        else noticeMsg = "Payment to " + beneficiary.name + " was rejected by risk policy. No funds moved.";
        WalletPayment payment = new WalletPayment(id, accountRef, beneficiaryRef, beneficiary.name, amount, now, status, cleanKey, riskBand, action, modelVersion);
        payment.riskScore = score;
        payments.save(payment);
        if (assessments != null && decision != null) assessments.save(new FraudAssessment("FA-" + UUID.randomUUID(), payment.id, requestId,
                decision.risk_score(), riskBand, action, serializeReasons(decision.reason_codes()), modelVersion, decision.latency_ms(), reviewStatus, now));
        if (auditLogs != null) auditLogs.save(new AuditLog("AUD-" + UUID.randomUUID(), accountRef, "PAYMENT_SCORED_" + status,
                "PAYMENT", payment.id, "action=" + action + ", band=" + riskBand + ", model=" + modelVersion, now));
        notifications.save(new WalletNotification(UUID.randomUUID().toString(), noticeMsg, now));
        return payment;
    }

    private WalletPayment matchingReplay(String key, String accountRef, String beneficiaryRef, BigDecimal amount) {
        if (key == null) return null;
        Optional<WalletPayment> existing = payments.findByIdempotencyKey(key);
        if (existing.isEmpty()) return null;
        WalletPayment original = existing.get();
        if (!original.accountReference.equals(accountRef) || !original.beneficiaryReference.equals(beneficiaryRef)
                || original.amount.compareTo(amount) != 0) {
            throw new IdempotencyConflictException("Idempotency key was already used for a different payment request.");
        }
        return original;
    }
    @Transactional
    public FraudAssessment resolveFraudCase(String assessmentId, String resolution, String adminActor, String note) {
        if (assessments == null) {
            throw new IllegalStateException("Fraud assessment persistence is not configured.");
        }
        String normRes = resolution == null ? "" : resolution.trim().toUpperCase(Locale.ROOT);
        if (!"APPROVE".equals(normRes) && !"REJECT".equals(normRes)) {
            throw new IllegalArgumentException("Resolution must be APPROVE or REJECT.");
        }

        FraudAssessment fa = assessments.findById(assessmentId)
                .orElseThrow(() -> new IllegalArgumentException("Fraud case not found."));
        if (!"PENDING".equals(fa.reviewStatus)) {
            throw new IllegalArgumentException("Fraud case is already resolved: " + fa.reviewStatus);
        }

        WalletPayment payment = payments.findById(fa.paymentId)
                .orElseThrow(() -> new IllegalArgumentException("Associated payment not found."));
        if ("APPROVE".equals(normRes) && "REJECTED".equals(payment.status)) {
            throw new IllegalArgumentException("A rejected policy-band payment cannot be approved by case review.");
        }
        Instant now = Instant.now();

        if ("APPROVE".equals(normRes)) {
            WalletAccount account = accounts.findForUpdate(payment.accountReference)
                    .orElseThrow(() -> new IllegalArgumentException("Account not found."));
            Beneficiary beneficiary = beneficiaries.findForUpdate(payment.beneficiaryReference)
                    .orElseThrow(() -> new IllegalArgumentException("Beneficiary not found."));
            account.balance = PaymentAmounts.subtract(account.balance, payment.amount);
            beneficiary.receivedBalance = beneficiary.receivedBalance.add(payment.amount);
            accounts.save(account);
            beneficiaries.save(beneficiary);
            payment.status = "COMPLETED";
            fa.reviewStatus = "APPROVED";
            notifications.save(new WalletNotification(
                    UUID.randomUUID().toString(),
                    "Held payment to " + payment.beneficiaryName + " was approved and completed.",
                    now
            ));
        } else {
            payment.status = "REJECTED";
            fa.reviewStatus = "REJECTED";
            notifications.save(new WalletNotification(
                    UUID.randomUUID().toString(),
                    "Held payment to " + payment.beneficiaryName + " was rejected after review (no funds moved).",
                    now
            ));
        }

        fa.reviewedBy = (adminActor == null || adminActor.isBlank()) ? "ADMIN" : adminActor.trim();
        fa.reviewNote = note;
        fa.reviewedAt = now;
        payments.save(payment);
        assessments.save(fa);

        if (auditLogs != null) {
            auditLogs.save(new AuditLog(
                    "AUD-" + UUID.randomUUID(),
                    fa.reviewedBy,
                    "ADMIN_CASE_" + fa.reviewStatus,
                    "FRAUD_ASSESSMENT",
                    fa.id,
                    "paymentId=" + payment.id + ", note=" + (note == null ? "" : note),
                    now
            ));
        }
        return fa;
    }

    private FraudScoringDtos.UserHistorySummary buildPastOnlyHistory(String accountRef, String beneficiaryRef, Instant now) {
        List<WalletPayment> prior = payments.findByAccountReferenceAndStatusAndCreatedAtBeforeOrderByCreatedAtDesc(accountRef, "COMPLETED", now);
        if (prior == null || prior.isEmpty()) {
            return new FraudScoringDtos.UserHistorySummary(
                    0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0,
                    null, null, null, true, false,
                    List.of(), List.of("dev_" + accountRef), 0, 1
            );
        }

        int c1h = 0, c24h = 0, c7d = 0, c30d = 0;
        double s1h = 0, s24h = 0, s7d = 0, s30d = 0, sumAll = 0;
        Set<String> knownRecs = new LinkedHashSet<>();
        Set<String> recs30d = new LinkedHashSet<>();

        for (WalletPayment p : prior) {
            double a = p.amount.doubleValue();
            sumAll += a;
            knownRecs.add(p.beneficiaryReference);
            long ageSec = Math.max(Duration.between(p.createdAt, now).getSeconds(), 0L);
            if (ageSec <= 3600L) { c1h++; s1h += a; }
            if (ageSec <= 86400L) { c24h++; s24h += a; }
            if (ageSec <= 7 * 86400L) { c7d++; s7d += a; }
            if (ageSec <= 30 * 86400L) { c30d++; s30d += a; recs30d.add(p.beneficiaryReference); }
        }

        int n = prior.size();
        double mean = sumAll / n;
        double m2 = 0.0;
        for (WalletPayment p : prior) {
            double d = p.amount.doubleValue() - mean;
            m2 += d * d;
        }
        double std = n >= 2 ? Math.sqrt(m2 / (n - 1)) : 0.0;
        double lastGap = Math.max(Duration.between(prior.get(0).createdAt, now).getSeconds(), 0L);
        List<String> recList = knownRecs.stream().limit(200).collect(Collectors.toList());

        return new FraudScoringDtos.UserHistorySummary(
                n, c1h, s1h, c24h, s24h, c7d, s7d, c30d, s30d,
                mean, std, lastGap, !knownRecs.contains(beneficiaryRef), false,
                recList, List.of("dev_" + accountRef), recs30d.size(), 1
        );
    }

    private static String serializeReasons(List<FraudScoringDtos.ReasonCode> reasons) {
        if (reasons == null || reasons.isEmpty()) {
            return "[]";
        }
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < reasons.size(); i++) {
            if (i > 0) sb.append(",");
            FraudScoringDtos.ReasonCode rc = reasons.get(i);
            sb.append("{\"code\":\"").append(esc(rc.code()))
                    .append("\",\"message\":\"").append(esc(rc.message())).append("\"}");
        }
        sb.append("]");
        return sb.toString();
    }

    private static String esc(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    @Transactional
    public WalletAccount createAccount(String name) {
        if (name == null || name.isBlank() || name.trim().length() > 80) {
            throw new IllegalArgumentException("Enter an account name of up to 80 characters.");
        }
        String reference = "SP" + UUID.randomUUID().toString().replace("-", "").substring(0, 12).toUpperCase(Locale.ROOT);
        return accounts.save(new WalletAccount(reference, name.trim(), new BigDecimal("0.00")));
    }

    @Transactional
    public Beneficiary addBeneficiary(String name, String reference) {
        if (name == null || name.isBlank() || name.trim().length() > 80 || reference == null || !reference.matches("SP[0-9]{6}")) {
            throw new IllegalArgumentException("Enter a name and simulated reference such as SP200123.");
        }
        if (beneficiaries.existsById(reference)) {
            throw new IllegalArgumentException("Beneficiary already exists.");
        }
        return beneficiaries.save(new Beneficiary(reference, name.trim()));
    }
}
