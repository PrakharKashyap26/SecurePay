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

        // 3. Anomalous student -> HOLD moves ZERO funds and creates PENDING FraudAssessment
        FraudScoringClient holdClient = req -> new FraudScoringDtos.ScoreResponse(
                req.request_id(), 0.88, "HIGH", "HOLD",
                List.of(new FraudScoringDtos.ReasonCode("HIGH_AMOUNT_VS_USER_HISTORY", "35x user average.")),
                "test-inr-v1", 5.1
        );
        var holdSvc = new DemoWalletService(accounts, beneficiaries, payments, notifications, holdClient, assessments, auditLogs);
        WalletPayment p2 = holdSvc.pay(acctRef, benRef, new BigDecimal("15000.00"), "idem-student-1", "dev_unknown", "C");
        assertEquals("ON_HOLD", p2.status);
        assertEquals(new BigDecimal("35000.00"), accounts.findById(acctRef).orElseThrow().balance);

        FraudAssessment fa = assessments.findByPaymentId(p2.id).orElseThrow();
        assertEquals("PENDING", fa.reviewStatus);
        assertEquals("test-inr-v1", fa.modelVersion);
        assertTrue(fa.reasonCodesJson.contains("HIGH_AMOUNT_VS_USER_HISTORY"));

        // 4. Admin APPROVE resolution -> atomically debits sender & credits beneficiary, logs audit
        FraudAssessment resolved = holdSvc.resolveFraudCase(fa.id, "APPROVE", "admin-user", "Verified by phone");
        assertEquals("APPROVED", resolved.reviewStatus);
        assertEquals(new BigDecimal("20000.00"), accounts.findById(acctRef).orElseThrow().balance);
        assertEquals(new BigDecimal("30000.00"), beneficiaries.findById(benRef).orElseThrow().receivedBalance);
        assertEquals("COMPLETED", payments.findById(p2.id).orElseThrow().status);
        assertFalse(auditLogs.findAllByOrderByCreatedAtDesc().isEmpty());
    }
}
