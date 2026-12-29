package com.securepay.payment;

import com.securepay.account.WalletAccount;
import com.securepay.account.WalletAccountRepository;
import com.securepay.beneficiary.Beneficiary;
import com.securepay.beneficiary.BeneficiaryRepository;
import com.securepay.notification.WalletNotification;
import com.securepay.notification.WalletNotificationRepository;
import com.securepay.fraud.AuditLog;
import com.securepay.fraud.AuditLogRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.time.Duration;
import java.time.Instant;
import java.util.HexFormat;
import java.util.UUID;

@Service
public class EmailOtpService {
    private static final SecureRandom RNG = new SecureRandom();
    private static final int MAX_ATTEMPTS = 5;
    private final EmailOtpRepository otps;
    private final WalletPaymentRepository payments;
    private final WalletAccountRepository accounts;
    private final BeneficiaryRepository beneficiaries;
    private final WalletNotificationRepository notifications;
    private final LocalEmailOutbox outbox;
    private final AuditLogRepository auditLogs;

    public EmailOtpService(EmailOtpRepository otps, WalletPaymentRepository payments,
                           WalletAccountRepository accounts, BeneficiaryRepository beneficiaries,
                           WalletNotificationRepository notifications, LocalEmailOutbox outbox, AuditLogRepository auditLogs) {
        this.otps = otps; this.payments = payments; this.accounts = accounts;
        this.beneficiaries = beneficiaries; this.notifications = notifications; this.outbox = outbox; this.auditLogs = auditLogs;
    }

    @Transactional
    public OtpStatus issue(String paymentId, boolean resend) {
        WalletPayment payment = payments.findById(paymentId).orElseThrow(() -> new IllegalArgumentException("Payment not found."));
        if (!"OTP_REQUIRED".equals(payment.status)) throw new IllegalArgumentException("Payment does not require OTP.");
        Instant now = Instant.now();
        EmailOtp old = otps.findForUpdateByPaymentId(paymentId).orElse(null);
        if (resend && old != null && now.isBefore(old.resendAfter)) throw new IllegalArgumentException("OTP resend cooldown is active.");
        if (!resend && old != null && !old.invalidated && !old.consumed && now.isBefore(old.expiresAt)) return status(old);
        byte[] salt = new byte[16]; RNG.nextBytes(salt);
        String saltHex = HexFormat.of().formatHex(salt);
        String code = "%06d".formatted(RNG.nextInt(1_000_000));
        EmailOtp otp = old == null ? new EmailOtp() : old;
        otp.id = old == null ? "OTP-" + UUID.randomUUID() : old.id; otp.paymentId = paymentId; otp.saltHex = saltHex;
        otp.codeHash = hash(saltHex, code); otp.createdAt = now; otp.expiresAt = now.plusSeconds(300);
        otp.resendAfter = now.plusSeconds(60); otp.failedAttempts = 0; otp.consumed = false; otp.invalidated = false;
        otps.save(otp);
        outbox.deliver(paymentId, code);
        return status(otp);
    }

    @Transactional(noRollbackFor = IllegalArgumentException.class)
    public OtpStatus verify(String paymentId, String code) {
        EmailOtp otp = otps.findForUpdateByPaymentId(paymentId).orElseThrow(() -> new IllegalArgumentException("OTP was not issued."));
        Instant now = Instant.now();
        if (otp.consumed) throw new IllegalArgumentException("OTP has already been used.");
        if (otp.invalidated || !now.isBefore(otp.expiresAt)) { otp.invalidated = true; otps.save(otp); throw new IllegalArgumentException("OTP expired or locked."); }
        if (code == null || !MessageDigest.isEqual(hash(otp.saltHex, code).getBytes(StandardCharsets.US_ASCII), otp.codeHash.getBytes(StandardCharsets.US_ASCII))) {
            otp.failedAttempts++;
            if (otp.failedAttempts >= MAX_ATTEMPTS) otp.invalidated = true;
            otps.save(otp);
            throw new IllegalArgumentException(otp.invalidated ? "OTP locked after five incorrect attempts." : "Incorrect OTP.");
        }
        WalletPayment payment = payments.findForUpdateById(paymentId).orElseThrow(() -> new IllegalArgumentException("Payment not found."));
        if (!"OTP_REQUIRED".equals(payment.status)) throw new IllegalArgumentException("Payment is no longer awaiting OTP.");
        WalletAccount account = accounts.findForUpdate(payment.accountReference).orElseThrow(() -> new IllegalArgumentException("Account not found."));
        Beneficiary beneficiary = beneficiaries.findForUpdate(payment.beneficiaryReference).orElseThrow(() -> new IllegalArgumentException("Beneficiary not found."));
        if (account.balance.compareTo(payment.amount) < 0) throw new IllegalArgumentException("Insufficient funds.");
        account.balance = PaymentAmounts.subtract(account.balance, payment.amount);
        beneficiary.receivedBalance = beneficiary.receivedBalance.add(payment.amount);
        payment.status = "COMPLETED"; payment.recommendedAction = "APPROVED";
        otp.consumed = true;
        accounts.save(account); beneficiaries.save(beneficiary); payments.save(payment); otps.save(otp);
        notifications.save(new WalletNotification(UUID.randomUUID().toString(), "Email OTP verified; payment completed.", now));
        auditLogs.save(new AuditLog("AUD-" + UUID.randomUUID(), payment.accountReference, "PAYMENT_OTP_VERIFIED",
                "PAYMENT", payment.id, "Payment settled after successful single-use OTP verification.", now));
        outbox.clear(paymentId);
        return status(otp);
    }

    @Transactional(readOnly = true)
    public OtpStatus statusFor(String paymentId) {
        EmailOtp otp = otps.findByPaymentId(paymentId).orElseThrow(() -> new IllegalArgumentException("OTP was not issued."));
        return status(otp);
    }

    public LocalEmailOutbox.Message localMessage(String paymentId) { return outbox.get(paymentId); }

    private static OtpStatus status(EmailOtp otp) {
        long remaining = Math.max(0, Duration.between(Instant.now(), otp.expiresAt).getSeconds());
        long resend = Math.max(0, Duration.between(Instant.now(), otp.resendAfter).getSeconds());
        return new OtpStatus(otp.paymentId, otp.consumed, otp.invalidated || !Instant.now().isBefore(otp.expiresAt),
                otp.failedAttempts, Math.max(0, MAX_ATTEMPTS - otp.failedAttempts), remaining, resend);
    }
    private static String hash(String salt, String code) {
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest((salt + ":" + code).getBytes(StandardCharsets.UTF_8))); }
        catch (Exception ex) { throw new IllegalStateException("SHA-256 unavailable", ex); }
    }
    public record OtpStatus(String paymentId, boolean consumed, boolean expiredOrLocked, int failedAttempts,
                            int remainingAttempts, long expiresInSeconds, long resendInSeconds) {}
}
