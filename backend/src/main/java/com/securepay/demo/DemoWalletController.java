package com.securepay.demo;

import com.securepay.account.*;
import com.securepay.beneficiary.*;
import com.securepay.notification.*;
import com.securepay.payment.*;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.math.BigDecimal;
import java.util.List;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import com.securepay.payment.EmailOtpService;
import com.securepay.payment.LocalEmailOutbox;
import com.securepay.fraud.AuditLog;
import com.securepay.fraud.AuditLogRepository;
import org.springframework.transaction.annotation.Transactional;

@RestController
@RequestMapping("/api/demo")
public class DemoWalletController {
    private final WalletAccountRepository accounts;
    private final BeneficiaryRepository beneficiaries;
    private final WalletPaymentRepository payments;
    private final WalletNotificationRepository notifications;
    private final DemoWalletService service;
    private final EmailOtpService otpService;
    private final boolean fixtureEnabled;
    private final AuditLogRepository auditLogs;

    public DemoWalletController(
            WalletAccountRepository accounts,
            BeneficiaryRepository beneficiaries,
            WalletPaymentRepository payments,
            WalletNotificationRepository notifications,
            DemoWalletService service,
            EmailOtpService otpService,
            AuditLogRepository auditLogs,
            @Value("${securepay.demo.fixture-mode-enabled:false}") boolean fixtureEnabled
    ) {
        this.accounts = accounts;
        this.beneficiaries = beneficiaries;
        this.payments = payments;
        this.notifications = notifications;
        this.service = service;
        this.otpService = otpService;
        this.auditLogs = auditLogs;
        this.fixtureEnabled = fixtureEnabled;
    }

    public record AccountView(String reference, String name, BigDecimal balance) {}
    public record BeneficiaryView(String reference, String name) {}
    public record PaymentView(
            String id,
            String accountReference,
            String beneficiaryReference,
            String beneficiaryName,
            BigDecimal amount,
            java.time.Instant createdAt,
            String status,
            String riskBand,
            String recommendedAction,
            String modelVersion,
            double riskScore
    ) {}
    public record NoticeView(String id, String message, java.time.Instant createdAt) {}
    public record PaymentRequest(
            String accountReference,
            String beneficiaryReference,
            BigDecimal amount,
            String idempotencyKey,
            String deviceId,
            String productCd,
            Boolean fixtureMode,
            Integer demoScenarioPercent
    ) {}
    public record AccountRequest(String name) {}
    public record BeneficiaryRequest(String name, String reference) {}

    @GetMapping("/accounts")
    public List<AccountView> accounts() {
        return accounts.findAll().stream().map(a -> new AccountView(a.reference, a.name, a.balance)).toList();
    }

    @PostMapping("/accounts")
    public AccountView createAccount(@RequestBody AccountRequest r) {
        WalletAccount a = service.createAccount(r.name());
        return new AccountView(a.reference, a.name, a.balance);
    }

    @GetMapping("/beneficiaries")
    public List<BeneficiaryView> beneficiaries() {
        return beneficiaries.findAll().stream().map(b -> new BeneficiaryView(b.reference, b.name)).toList();
    }

    @PostMapping("/beneficiaries")
    public BeneficiaryView add(@RequestBody BeneficiaryRequest r) {
        Beneficiary b = service.addBeneficiary(r.name(), r.reference());
        return new BeneficiaryView(b.reference, b.name);
    }

    @GetMapping("/payments")
    public List<PaymentView> payments() {
        return payments.findAllByOrderByCreatedAtDesc().stream().map(this::view).toList();
    }

    @GetMapping("/payments/{id}")
    public PaymentView payment(@PathVariable String id) {
        return view(payments.findById(id).orElseThrow(() -> new IllegalArgumentException("Payment not found.")));
    }

    @PostMapping("/payments")
    public PaymentView pay(
            @RequestHeader(value = "Idempotency-Key", required = false) String headerKey,
            @RequestBody PaymentRequest r
    ) {
        String key = (headerKey != null && !headerKey.isBlank()) ? headerKey : r.idempotencyKey();
        boolean fixtureMode = Boolean.TRUE.equals(r.fixtureMode());
        if (fixtureMode && !fixtureEnabled) throw new IllegalArgumentException("Fixture mode is disabled in this profile.");
        WalletPayment payment = service.pay(r.accountReference(), r.beneficiaryReference(), r.amount(), key, r.deviceId(), r.productCd(), fixtureMode, r.demoScenarioPercent());
        if ("OTP_REQUIRED".equals(payment.status)) otpService.issue(payment.id, false);
        return view(payment);
    }

    public record OtpRequest(String code) {}
    @PostMapping("/payments/{id}/confirm")
    @Transactional
    public PaymentView confirm(@PathVariable String id) {
        WalletPayment p = payments.findForUpdateById(id).orElseThrow(() -> new IllegalArgumentException("Payment not found."));
        if (!"CONFIRMATION_REQUIRED".equals(p.status)) throw new IllegalArgumentException("Payment does not need confirmation.");
        // Confirmation only acknowledges the warning; account debit is still handled atomically here.
        var account = accounts.findForUpdate(p.accountReference).orElseThrow(() -> new IllegalArgumentException("Account not found."));
        var beneficiary = beneficiaries.findForUpdate(p.beneficiaryReference).orElseThrow(() -> new IllegalArgumentException("Beneficiary not found."));
        if (account.balance.compareTo(p.amount) < 0) throw new IllegalArgumentException("Insufficient funds.");
        account.balance = PaymentAmounts.subtract(account.balance, p.amount); beneficiary.receivedBalance = beneficiary.receivedBalance.add(p.amount);
        accounts.save(account); beneficiaries.save(beneficiary); p.status = "COMPLETED"; p.recommendedAction = "APPROVED";
        auditLogs.save(new AuditLog("AUD-" + java.util.UUID.randomUUID(), p.accountReference, "PAYMENT_CONFIRMED",
                "PAYMENT", p.id, "Customer explicitly confirmed a warning-band transfer.", java.time.Instant.now()));
        return view(payments.save(p));
    }
    @GetMapping("/payments/{id}/otp")
    public EmailOtpService.OtpStatus otpStatus(@PathVariable String id) { return otpService.statusFor(id); }
    @PostMapping("/payments/{id}/otp/resend")
    public EmailOtpService.OtpStatus resendOtp(@PathVariable String id) { return otpService.issue(id, true); }
    @PostMapping("/payments/{id}/otp/verify")
    public EmailOtpService.OtpStatus verifyOtp(@PathVariable String id, @RequestBody OtpRequest request) { return otpService.verify(id, request.code()); }
    @GetMapping("/dev-outbox/{paymentId}")
    public LocalEmailOutbox.Message devOutbox(@PathVariable String paymentId) {
        if (!fixtureEnabled) throw new IllegalArgumentException("Local OTP outbox is disabled in this profile.");
        LocalEmailOutbox.Message message = otpService.localMessage(paymentId);
        if (message == null) throw new IllegalArgumentException("No local OTP message found.");
        return message;
    }

    @GetMapping("/notifications")
    public List<NoticeView> notifications() {
        return notifications.findAllByOrderByCreatedAtDesc().stream()
                .map(n -> new NoticeView(n.id, n.message, n.createdAt)).toList();
    }

    private PaymentView view(WalletPayment p) {
        return new PaymentView(
                p.id, p.accountReference, p.beneficiaryReference, p.beneficiaryName,
                p.amount, p.createdAt, p.status, p.riskBand, p.recommendedAction, p.modelVersion, p.riskScore
        );
    }

    @ExceptionHandler(IllegalArgumentException.class)
    @ResponseStatus(HttpStatus.BAD_REQUEST)
    public Map<String, String> invalid(IllegalArgumentException ex) {
        return Map.of("message", ex.getMessage());
    }

    @ExceptionHandler(IdempotencyConflictException.class)
    public ResponseEntity<Map<String, String>> idempotencyConflict(IdempotencyConflictException ex) {
        return ResponseEntity.status(HttpStatus.CONFLICT).body(Map.of("message", ex.getMessage()));
    }
}
