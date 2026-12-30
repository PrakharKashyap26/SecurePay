package com.securepay.fraud;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class RiskPolicyTest {
    @Test void appliesExactHalfOpenBandsAndBoundaries() {
        assertEquals("APPROVED", RiskPolicy.decide(0.0).status());
        assertEquals("APPROVED", RiskPolicy.decide(0.399999).status());
        assertEquals("CONFIRMATION_REQUIRED", RiskPolicy.decide(0.40).status());
        assertEquals("CONFIRMATION_REQUIRED", RiskPolicy.decide(0.599999).status());
        assertEquals("OTP_REQUIRED", RiskPolicy.decide(0.60).status());
        assertEquals("OTP_REQUIRED", RiskPolicy.decide(0.799999).status());
        assertEquals("REJECTED", RiskPolicy.decide(0.80).status());
        assertEquals("REJECTED", RiskPolicy.decide(1.0).status());
    }
    @Test void rejectsInvalidScores() {
        assertThrows(IllegalArgumentException.class, () -> RiskPolicy.decide(-0.01));
        assertThrows(IllegalArgumentException.class, () -> RiskPolicy.decide(1.01));
        assertThrows(IllegalArgumentException.class, () -> RiskPolicy.decide(Double.NaN));
    }
}
