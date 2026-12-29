package com.securepay.fraud;

import com.securepay.demo.DemoWalletService;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

import java.util.List;
import java.util.Map;

/**
 * ADMIN-only fraud case inspection and resolution endpoints.
 * Protected via X-Admin-Key header configured by SECUREPAY_ADMIN_KEY.
 */
@RestController
@RequestMapping("/api/admin/fraud-cases")
public class AdminFraudCaseController {
    private final FraudAssessmentRepository assessments;
    private final AuditLogRepository auditLogs;
    private final DemoWalletService walletService;
    private final String adminKey;

    public AdminFraudCaseController(
            FraudAssessmentRepository assessments,
            AuditLogRepository auditLogs,
            DemoWalletService walletService,
            @Value("${securepay.admin.key:}") String adminKey
    ) {
        this.assessments = assessments;
        this.auditLogs = auditLogs;
        this.walletService = walletService;
        this.adminKey = adminKey;
    }

    public record ResolutionRequest(String resolution, String note, String reviewedBy) {}

    @GetMapping
    public List<FraudAssessment> listCases(
            @RequestHeader(value = "X-Admin-Key", required = false) String providedKey,
            @RequestParam(value = "status", required = false) String status
    ) {
        requireAdmin(providedKey);
        if (status != null && !status.isBlank()) {
            return assessments.findByReviewStatusOrderByCreatedAtDesc(status.trim().toUpperCase());
        }
        return assessments.findAllByOrderByCreatedAtDesc();
    }

    @PatchMapping("/{id}")
    public FraudAssessment resolveCase(
            @RequestHeader(value = "X-Admin-Key", required = false) String providedKey,
            @PathVariable String id,
            @RequestBody ResolutionRequest req
    ) {
        requireAdmin(providedKey);
        return walletService.resolveFraudCase(id, req.resolution(), req.reviewedBy(), req.note());
    }

    @GetMapping("/audit-logs")
    public List<AuditLog> auditLogs(@RequestHeader(value = "X-Admin-Key", required = false) String providedKey) {
        requireAdmin(providedKey);
        return auditLogs.findAllByOrderByCreatedAtDesc();
    }

    private void requireAdmin(String providedKey) {
        if (adminKey == null || adminKey.isBlank() || providedKey == null || !providedKey.equals(adminKey)) {
            throw new ResponseStatusException(HttpStatus.FORBIDDEN, "Admin authorization required.");
        }
    }

    @ExceptionHandler(IllegalArgumentException.class)
    @ResponseStatus(HttpStatus.BAD_REQUEST)
    public Map<String, String> badRequest(IllegalArgumentException ex) {
        return Map.of("message", ex.getMessage());
    }
}
