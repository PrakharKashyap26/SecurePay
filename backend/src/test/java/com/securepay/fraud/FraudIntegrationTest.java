package com.securepay.fraud;

import com.securepay.account.WalletAccount;
import com.securepay.account.WalletAccountRepository;
import com.securepay.beneficiary.Beneficiary;
import com.securepay.beneficiary.BeneficiaryRepository;
import com.securepay.demo.DemoWalletService;
import com.securepay.notification.WalletNotificationRepository;
import com.securepay.payment.WalletPayment;
import com.securepay.payment.WalletPaymentRepository;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.TestPropertySource;

import java.math.BigDecimal;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

@SpringBootTest
@ActiveProfiles("test")
@TestPropertySource(properties = {
        "securepay.fraud.enabled=true",
        "securepay.fraud.url=http://127.0.0.1:1",
        "securepay.fraud.connect-timeout-ms=100",
        "securepay.fraud.read-timeout-ms=100"
})
class FraudIntegrationTest {

    @Autowired WalletAccountRepository accounts;
    @Autowired BeneficiaryRepository beneficiaries;
    @Autowired WalletPaymentRepository payments;
    @Autowired WalletNotificationRepository notifications;
    @Autowired FraudAssessmentRepository assessments;
    @Autowired AuditLogRepository auditLogs;
    @Autowired HttpFraudScoringClient httpClient;
    @Autowired DemoWalletService walletService;

    @Test
    void timeoutFallbackHoldsWithoutMovingFunds() {
        var req = new FraudScoringDtos.ScoreRequest(
                "req-timeout-1",
                new FraudScoringDtos.TransactionPayload("tx1", "u1", "r1", 1000.0, 15000.0, "INR", "W", "visa", "debit", false, "mobile", "d1"),
                new FraudScoringDtos.UserHistorySummary(0, 0, 0, 0, 0, 0, 0, 0, 0, null, null, null, true, false, List.of(), List.of(), 0, 1)
        );
        var resp = httpClient.score(req);
        assertEquals("HOLD", resp.recommended_action());
        assertEquals("HIGH", resp.risk_band());
        assertEquals("FALLBACK_UNAVAILABLE", resp.model_version());
        assertEquals("ML_SERVICE_TIMEOUT", resp.reason_codes().get(0).code());

        String accountRef = "SP_FRD_OUTAGE";
        String beneficiaryRef = "SP900124";
        accounts.save(new WalletAccount(accountRef, "Outage fixture", new BigDecimal("1000.00")));
        beneficiaries.save(new Beneficiary(beneficiaryRef, "Outage recipient"));
        WalletPayment payment = walletService.pay(accountRef, beneficiaryRef, new BigDecimal("25.00"));
        assertEquals("REJECTED", payment.status, "100% fallback risk follows the authoritative >=80% band");
        assertEquals("FALLBACK_UNAVAILABLE", payment.modelVersion);
        assertEquals(new BigDecimal("1000.00"), accounts.findById(accountRef).orElseThrow().balance);
    }

    @Test
    @org.springframework.transaction.annotation.Transactional
    void approveHoldAdminResolutionAndIdempotencyWorkEndToEnd() {
        String acctRef = "SP_FRD_1";
        String benRef = "SP900123";
        accounts.save(new WalletAccount(acctRef, "Merchant Demo", new BigDecimal("50000.00")));
        beneficiaries.save(new Beneficiary(benRef, "Vendor A"));

        // 1. Routine merchant -> APPROVE moves balances atomically
        FraudScoringClient approveClient = req -> new FraudScoringDtos.ScoreResponse(
                req.request_id(), 0.02, "LOW", "APPROVE",
                List.of(new FraudScoringDtos.ReasonCode("NORMAL_PATTERN", "Routine merchant transfer.")),
                "test-inr-v1", 4.2
        );
        var approveSvc = new DemoWalletService(accounts, beneficiaries, payments, notifications, approveClient, assessments, auditLogs);
        WalletPayment p1 = approveSvc.pay(acctRef, benRef, new BigDecimal("15000.00"), "idem-merchant-1", "dev_pos", "W");
        assertEquals("COMPLETED", p1.status);
        assertEquals(new BigDecimal("35000.00"), accounts.findById(acctRef).orElseThrow().balance);
        assertEquals(new BigDecimal("15000.00"), beneficiaries.findById(benRef).orElseThrow().receivedBalance);

        // 2. Duplicate idempotency key -> returns same payment, NO double debit
        WalletPayment p1Dup = approveSvc.pay(acctRef, benRef, new BigDecimal("15000.00"), "idem-merchant-1", "dev_pos", "W");
        assertEquals(p1.id, p1Dup.id);
        assertEquals(new BigDecimal("35000.00"), accounts.findById(acctRef).orElseThrow().balance);
        assertThrows(com.securepay.payment.IdempotencyConflictException.class,
                () -> approveSvc.pay(acctRef, benRef, new BigDecimal("14000.00"), "idem-merchant-1", "dev_pos", "W"));
        assertEquals(new BigDecimal("35000.00"), accounts.findById(acctRef).orElseThrow().balance);

        // 3. The authoritative high-risk band rejects, regardless of the model's HOLD label.
        FraudScoringClient holdClient = req -> new FraudScoringDtos.ScoreResponse(
                req.request_id(), 0.88, "HIGH", "HOLD",
                List.of(new FraudScoringDtos.ReasonCode("HIGH_AMOUNT_VS_USER_HISTORY", "35x user average.")),
                "test-inr-v1", 5.1
        );
        var holdSvc = new DemoWalletService(accounts, beneficiaries, payments, notifications, holdClient, assessments, auditLogs);
        WalletPayment p2 = holdSvc.pay(acctRef, benRef, new BigDecimal("15000.00"), "idem-student-1", "dev_unknown", "C");
        assertEquals("REJECTED", p2.status);
        assertEquals(new BigDecimal("35000.00"), accounts.findById(acctRef).orElseThrow().balance);

        FraudAssessment rejected = assessments.findByPaymentId(p2.id).orElseThrow();
        assertEquals("NONE", rejected.reviewStatus);
        assertEquals("REJECTED", rejected.recommendedAction);
        assertEquals("test-inr-v1", rejected.modelVersion);
        assertTrue(rejected.reasonCodesJson.contains("HIGH_AMOUNT_VS_USER_HISTORY"));

        // Legacy/manual review records remain resolvable without making rejected-band payments approvable.
        WalletPayment held = payments.save(new WalletPayment("TX-LEGACY-HOLD", acctRef, benRef, "Vendor A",
                new BigDecimal("1000.00"), java.time.Instant.now(), "ON_HOLD", "idem-legacy-hold", "HIGH", "HOLD", "legacy-review"));
        FraudAssessment fa = assessments.save(new FraudAssessment("FA-LEGACY-HOLD", held.id, "req-legacy-hold", .70,
                "HIGH", "HOLD", "[]", "legacy-review", 1.0, "PENDING", java.time.Instant.now()));
        FraudAssessment resolved = holdSvc.resolveFraudCase(fa.id, "APPROVE", "admin-user", "Verified by phone");
        assertEquals("APPROVED", resolved.reviewStatus);
        assertEquals(new BigDecimal("34000.00"), accounts.findById(acctRef).orElseThrow().balance);
        assertEquals(new BigDecimal("16000.00"), beneficiaries.findById(benRef).orElseThrow().receivedBalance);
        assertEquals("COMPLETED", payments.findById(held.id).orElseThrow().status);
        assertThrows(IllegalArgumentException.class, () -> holdSvc.resolveFraudCase(rejected.id, "APPROVE", "admin-user", "Rejected bands cannot be overridden."));
        assertFalse(auditLogs.findAllByOrderByCreatedAtDesc().isEmpty());
    }
}
