package com.securepay.fraud;

import jakarta.persistence.*;
import java.time.Instant;

@Entity
@Table(name = "audit_logs")
public class AuditLog {
    @Id
    public String id;

    @Column(nullable = false)
    public String actor;

    @Column(nullable = false)
    public String action;

    @Column(nullable = false)
    public String entityType;

    @Column(nullable = false)
    public String entityId;

    @Column(length = 2000)
    public String details;

    @Column(nullable = false)
    public Instant createdAt;

    protected AuditLog() {}

    public AuditLog(String id, String actor, String action, String entityType, String entityId, String details, Instant createdAt) {
        this.id = id;
        this.actor = actor;
        this.action = action;
        this.entityType = entityType;
        this.entityId = entityId;
        this.details = details;
        this.createdAt = createdAt;
    }
}
