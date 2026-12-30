package com.securepay.payment;

import org.springframework.data.jpa.repository.JpaRepository;
import java.util.Optional;
import jakarta.persistence.LockModeType;
import org.springframework.data.jpa.repository.Lock;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

public interface EmailOtpRepository extends JpaRepository<EmailOtp, String> {
    Optional<EmailOtp> findByPaymentId(String paymentId);
    @Lock(LockModeType.PESSIMISTIC_WRITE)
    @Query("select o from EmailOtp o where o.paymentId = :paymentId")
    Optional<EmailOtp> findForUpdateByPaymentId(@Param("paymentId") String paymentId);
}
