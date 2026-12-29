package com.securepay.demo;

import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Table;

/** Demo identity/role metadata; privileged endpoints still require SECUREPAY_ADMIN_KEY. */
@Entity @Table(name = "demo_user_roles")
public class DemoUserRole {
    @Id public String username;
    public String displayName;
    public String role;
    protected DemoUserRole() {}
    public DemoUserRole(String username, String displayName, String role) {
        this.username = username; this.displayName = displayName; this.role = role;
    }
}
