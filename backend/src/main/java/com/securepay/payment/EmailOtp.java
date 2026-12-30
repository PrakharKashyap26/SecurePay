package com.securepay.payment;

import jakarta.persistence.*;
import java.time.Instant;

@Entity
@Table(name = "payment_email_otps")
public class EmailOtp {
    @Id public String id;
    @Column(nullable = false, unique = true) public String paymentId;
    @Column(nullable = false, length = 64) public String saltHex;
    @Column(nullable = false, length = 64) public String codeHash;
    @Column(nullable = false) public Instant createdAt;
    @Column(nullable = false) public Instant expiresAt;
    @Column(nullable = false) public Instant resendAfter;
    @Column(nullable = false) public int failedAttempts;
    @Column(nullable = false) public boolean consumed;
    @Column(nullable = false) public boolean invalidated;
    protected EmailOtp() {}
}
