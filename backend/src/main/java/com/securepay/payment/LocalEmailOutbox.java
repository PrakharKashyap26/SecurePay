package com.securepay.payment;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;

/** In-memory local demo sink. It has no SMTP transport and is not persisted. */
@Component
public class LocalEmailOutbox {
    private static final Logger log = LoggerFactory.getLogger(LocalEmailOutbox.class);
    private final ConcurrentMap<String, Message> messages = new ConcurrentHashMap<>();
    public record Message(String paymentId, String code, long expiresInSeconds) {}
    public void deliver(String paymentId, String code) {
        messages.put(paymentId, new Message(paymentId, code, 300));
        log.info("[LOCAL EMAIL OUTBOX] payment={} OTP={} (expires in 300 seconds)", paymentId, code);
    }
    public Message get(String paymentId) { return messages.get(paymentId); }
    public void clear(String paymentId) { messages.remove(paymentId); }
}
