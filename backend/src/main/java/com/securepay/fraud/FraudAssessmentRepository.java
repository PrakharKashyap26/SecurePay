package com.securepay.fraud;

import org.springframework.data.jpa.repository.JpaRepository;
import java.util.List;
import java.util.Optional;

public interface FraudAssessmentRepository extends JpaRepository<FraudAssessment, String> {
    List<FraudAssessment> findAllByOrderByCreatedAtDesc();
    List<FraudAssessment> findByReviewStatusOrderByCreatedAtDesc(String reviewStatus);
    Optional<FraudAssessment> findByPaymentId(String paymentId);
}
