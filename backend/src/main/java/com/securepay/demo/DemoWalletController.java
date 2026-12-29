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

@RestController
@RequestMapping("/api/demo")
public class DemoWalletController {
    private final WalletAccountRepository accounts;
    private final BeneficiaryRepository beneficiaries;
    private final WalletPaymentRepository payments;
    private final WalletNotificationRepository notifications;
    private final DemoWalletService service;

    public DemoWalletController(
            WalletAccountRepository accounts,
            BeneficiaryRepository beneficiaries,
            WalletPaymentRepository payments,
            WalletNotificationRepository notifications,
            DemoWalletService service
    ) {
        this.accounts = accounts;
        this.beneficiaries = beneficiaries;
        this.payments = payments;
        this.notifications = notifications;
        this.service = service;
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
            String modelVersion
    ) {}
    public record NoticeView(String id, String message, java.time.Instant createdAt) {}
    public record PaymentRequest(
            String accountReference,
            String beneficiaryReference,
            BigDecimal amount,
            String idempotencyKey,
            String deviceId,
            String productCd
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
        return view(service.pay(r.accountReference(), r.beneficiaryReference(), r.amount(), key, r.deviceId(), r.productCd()));
    }

    @GetMapping("/notifications")
    public List<NoticeView> notifications() {
        return notifications.findAllByOrderByCreatedAtDesc().stream()
                .map(n -> new NoticeView(n.id, n.message, n.createdAt)).toList();
    }

    private PaymentView view(WalletPayment p) {
        return new PaymentView(
                p.id, p.accountReference, p.beneficiaryReference, p.beneficiaryName,
                p.amount, p.createdAt, p.status, p.riskBand, p.recommendedAction, p.modelVersion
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
