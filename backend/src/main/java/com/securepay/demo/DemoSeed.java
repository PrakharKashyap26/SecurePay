package com.securepay.demo;

import com.securepay.account.*;
import com.securepay.beneficiary.*;
import com.securepay.payment.*;
import com.securepay.fraud.FraudAssessment;
import com.securepay.fraud.FraudAssessmentRepository;
import org.springframework.boot.CommandLineRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Profile;
import java.math.BigDecimal;
import java.time.Instant;
import java.util.List;

@Configuration
@Profile({"demo", "dev", "test"})
public class DemoSeed {
    @Bean
    CommandLineRunner seedDemo(WalletAccountRepository accounts, BeneficiaryRepository beneficiaries,
                               WalletPaymentRepository payments, DemoUserRoleRepository roles,
                               FraudAssessmentRepository assessments) {
        return args -> {
            seedAccount(accounts, "SP100284", "Savings account", "84250.50");
            seedAccount(accounts, "SP100619", "Everyday account", "12400.00");
            seedAccount(accounts, "SP100843", "New wallet (low history)", "6500.00");
            seedAccount(accounts, "SP300001", "Demo merchant wallet", "18120.00");
            seedBeneficiary(beneficiaries, "SP200381", "Rohan Mehta");
            seedBeneficiary(beneficiaries, "SP200572", "Priya Kapoor");
            seedBeneficiary(beneficiaries, "SP300001", "SecurePay Demo Merchant");
            if (!roles.existsById("admin")) roles.save(new DemoUserRole("admin", "Demo Fraud Reviewer", "REVIEWER_ADMIN"));
            seedHistory(payments, "HIST-SP100284-1", "SP100284", "SP200381", "Rohan Mehta", "220.00", 12);
            seedHistory(payments, "HIST-SP100284-2", "SP100284", "SP200572", "Priya Kapoor", "1380.00", 7);
            seedHistory(payments, "HIST-SP100284-3", "SP100284", "SP200381", "Rohan Mehta", "95.00", 3);
            seedHistory(payments, "HIST-SP100619-1", "SP100619", "SP300001", "SecurePay Demo Merchant", "560.00", 5);
            WalletPayment rejected;
            if (!payments.existsById("DEMO-REJECTED-CASE")) {
                rejected = new WalletPayment("DEMO-REJECTED-CASE", "SP100284", "SP200572", "Priya Kapoor",
                        new BigDecimal("1800.00"), Instant.now().minusSeconds(172800), "REJECTED", "DEMO-REJECTED-CASE",
                        "CRITICAL", "REJECTED", "SEEDED_DEMO_REVIEW");
                rejected.riskScore = .85;
                rejected = payments.save(rejected);
            }
            else rejected = payments.findById("DEMO-REJECTED-CASE").orElseThrow();
            if (assessments.findByPaymentId(rejected.id).isEmpty()) assessments.save(new FraudAssessment("FA-DEMO-REJECTED-CASE",
                    rejected.id, "REQ-DEMO-REJECTED-CASE", .85, "CRITICAL", "REJECTED",
                    "[{\"code\":\"DEMO_REVIEW_CASE\",\"message\":\"Seeded rejected-band example; review cannot authorize settlement.\"}]",
                    "SEEDED_DEMO_REVIEW", 0.0, "PENDING", rejected.createdAt));
        };
    }
    private static void seedAccount(WalletAccountRepository repo, String id, String name, String balance) {
        if (!repo.existsById(id)) repo.save(new WalletAccount(id, name, new BigDecimal(balance)));
    }
    private static void seedBeneficiary(BeneficiaryRepository repo, String id, String name) {
        if (!repo.existsById(id)) repo.save(new Beneficiary(id, name));
    }
    private static void seedHistory(WalletPaymentRepository repo, String id, String account, String recipient,
                                    String name, String amount, int daysAgo) {
        if (!repo.existsById(id)) repo.save(new WalletPayment(id, account, recipient, name, new BigDecimal(amount),
                Instant.now().minusSeconds(daysAgo * 86400L), "COMPLETED", null, "LOW", "APPROVED", "SEEDED_DEMO_HISTORY"));
    }
}
