# SecurePay Fraud Scoring Service — Integration Guide (v1)

**Contract Schema:** [fraud_scoring_v1.schema.json](file:///C:/Users/Prakhar%20Kashyap/OneDrive/Desktop/rm&ipr/contracts/fraud_scoring_v1.schema.json)  
**Service Entrypoint:** `ml.service.app:app` (`POST /v1/score`, `GET /v1/health`, `GET /v1/model`)

> **Authority Boundary:** PostgreSQL (via the planned Spring Boot modular monolith) is the **sole authoritative source** for accounts, balances, transaction state, and audit logs. The Python FastAPI ML service is **stateless** and returns **risk evidence only** — it never reads/writes the database and never debits or credits funds.

---

## 1. Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/v1/health` | Liveness/readiness check (`status`, `model_loaded`, `model_version`). |
| `GET` | `/v1/model` | Returns active `model_version`, `run_id`, calibration method, anomaly blend weight, and threshold policy. |
| `POST` | `/v1/score` | Accepts `request_id`, `txn`, `user_history_summary`. Returns `risk_score`, `risk_band`, `recommended_action`, `reason_codes`, `model_version`, `latency_ms`. |

---

## 2. Idempotency Rules

1. **Caller-Generated `request_id`:** Spring Boot MUST generate and persist a stable `request_id` (e.g., UUID or `<paymentId>:<attemptNumber>`) before calling `POST /v1/score`.
2. **Deterministic Stateless Scoring:** For the same `(request_id, txn, user_history_summary)` payload and same `model_version`, the ML service is deterministic and returns identical `risk_score`, `risk_band`, `recommended_action`, and `reason_codes`. (Only `latency_ms` may vary slightly.)
3. **Deduplication Ownership:** Payment idempotency (preventing double-debit on retries) lives in **PostgreSQL** via a unique constraint on `transactions.idempotency_key`. On retry of a conflicting payload with the same key, Spring Boot returns `409 Conflict` without calling the ML service again.

---

## 3. Timeout, Error & Safe Fallback Rules

**Fail-Safe Principle:** An ML outage, timeout, malformed response, or `5xx` error must **NEVER** result in silent `APPROVE`.

| Scenario | Recommended Spring Boot Action | Ledger State |
| :--- | :--- | :--- |
| Connect timeout > `200 ms` or Read timeout > `500 ms` | Retry once with same `request_id` (jitter `50 ms`). If still failing -> **`HOLD`** (or `STEP_UP` for very low-value repeat transfers only if explicitly approved by policy). | **No balance movement.** Persist `status = ON_HOLD`, `model_version = "FALLBACK_UNAVAILABLE"`, reason code `ML_SERVICE_TIMEOUT`. |
| HTTP `422 Unprocessable Entity` (schema mismatch) | Do **not** retry blindly. Alert/log payload contract mismatch -> **`HOLD`**. | **No balance movement.** |
| HTTP `500` / `503` (`model_loaded = false`) | Circuit-break after consecutive failures -> **`HOLD`** + queue for admin review. | **No balance movement.** |
| Valid `200 OK` | Apply Spring Boot policy using returned `risk_score`, `risk_band`, `recommended_action`, and persist `reason_codes` + `model_version`. | Debit/credit **only** if final policy outcome is `APPROVE` (or after verified `STEP_UP` / admin approval). |

---

## 4. Drop-In Checklist for Wiring Spring Boot + PostgreSQL Later

- [ ] **HTTP Client:** Add a typed client (`RestClient` or `WebClient`) configured with `connectTimeout = 200 ms`, `readTimeout = 500 ms`, and base URL from environment variable `FRAUD_SERVICE_URL` (default `http://localhost:8000`).
- [ ] **DTO Parity:** Mirror `ScoreRequest` and `ScoreResponse` Java records strictly against `contracts/fraud_scoring_v1.schema.json`. Enforce `additionalProperties = false` in contract tests.
- [ ] **Past-Only Context Query:** Build `user_history_summary` in PostgreSQL using **strictly prior transactions** (`created_at < current_tx_created_at`, excluding the current pending row) for `1h`, `24h`, `7d`, and `30d` windows, plus prior mean/std and known recipient/device checks.
- [ ] **Atomic Persistence:** Store `fraud_assessments` (`transaction_id`, `request_id`, `risk_score`, `risk_band`, `recommended_action`, `reason_codes_json`, `model_version`, `latency_ms`, `created_at`) in the **same transaction boundary** that transitions the payment state.
- [ ] **Admin Review Flow:** Surface `reason_codes` plainly in the `ADMIN`-only fraud review endpoint (`GET /api/admin/fraud-cases`). Never auto-execute irreversible funds movement from a score alone.
- [ ] **Fallback Test:** Add a Spring Boot integration test with WireMock simulating ML timeout (`600 ms`) and `503` to assert `ON_HOLD` and zero balance mutation.
- [ ] **Contract Smoke Test:** Before deploying a new model run, run `pytest ml/tests/test_service.py` against the updated `ml/artifacts/latest_run.txt`.
