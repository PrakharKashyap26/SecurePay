package com.securepay.payment;

import org.springframework.data.jpa.repository.JpaRepository;
import java.time.Instant;
import java.util.List;
import java.util.Optional;

public interface WalletPaymentRepository extends JpaRepository<WalletPayment, String> {
    List<WalletPayment> findAllByOrderByCreatedAtDesc();
    Optional<WalletPayment> findByIdempotencyKey(String idempotencyKey);
    List<WalletPayment> findByAccountReferenceAndCreatedAtBeforeOrderByCreatedAtDesc(String accountReference, Instant before);
}
