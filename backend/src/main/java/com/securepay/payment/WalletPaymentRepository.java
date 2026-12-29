package com.securepay.payment;

import org.springframework.data.jpa.repository.JpaRepository;
import java.time.Instant;
import java.util.List;
import java.util.Optional;
import jakarta.persistence.LockModeType;
import org.springframework.data.jpa.repository.Lock;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

public interface WalletPaymentRepository extends JpaRepository<WalletPayment, String> {
    List<WalletPayment> findAllByOrderByCreatedAtDesc();
    Optional<WalletPayment> findByIdempotencyKey(String idempotencyKey);
    List<WalletPayment> findByAccountReferenceAndCreatedAtBeforeOrderByCreatedAtDesc(String accountReference, Instant before);
    List<WalletPayment> findByAccountReferenceAndStatusAndCreatedAtBeforeOrderByCreatedAtDesc(String accountReference, String status, Instant before);
    @Lock(LockModeType.PESSIMISTIC_WRITE)
    @Query("select p from WalletPayment p where p.id = :id")
    Optional<WalletPayment> findForUpdateById(@Param("id") String id);
}
