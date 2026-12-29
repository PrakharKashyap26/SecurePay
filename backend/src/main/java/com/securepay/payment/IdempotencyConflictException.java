package com.securepay.payment;

/** Raised when an idempotency key is reused for a different payment request. */
public class IdempotencyConflictException extends RuntimeException {
    public IdempotencyConflictException(String message) {
        super(message);
    }
}
