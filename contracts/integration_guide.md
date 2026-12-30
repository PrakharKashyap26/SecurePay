# SecurePay service integration (v1)

The JSON Schema in [fraud_scoring_v1.schema.json](fraud_scoring_v1.schema.json) describes requests and responses for both score routes. Spring Boot owns identity, payment state, policy decisions, balance locks, idempotency, and audit records. FastAPI is stateless and never mutates the ledger.

## FastAPI routes

| Method | Route | Behavior |
| --- | --- | --- |
| GET | `/health` | Liveness response; reports degraded when no model artifact is loaded. |
| GET | `/ready` | Returns 503 if the transaction model is unavailable. |
| GET | `/v1/health` | Versioned health compatibility route. |
| GET | `/v1/model` | Active transaction-model metadata and its research policy metadata. |
| POST | `/v1/score` | Transaction-only calibrated risk, model reasons, and model action. |
| POST | `/v1/assess` | Same transaction evidence plus independent URL/QR assessment fields. |

`/v1/assess` returns `fraudProbabilityPct` / `riskIndex` and `modelReasons` independently from `urlPhishingProbabilityPct`, `qrStatus`, `quishingReasons`, and `payloadMismatch`. URL phishing is never averaged into transaction fraud risk. QR image bytes are decoded locally; the parser does not fetch a URL.

## Demo fixtures

`fixture_mode` defaults to `false`. When explicitly enabled, `demo_scenario_percent` must be 35, 55, 65, 75, or 85. Responses identify `model_version = DEMO_FIXTURE_ONLY`, include the fixture fields, and state that the response is a deterministic policy walkthrough rather than model inference. The backend enables fixture requests only in the demo profile by default. They are not training or benchmark results.

## Backend policy and ledger behavior

The Java `RiskPolicy` is authoritative and applies half-open bands to the returned transaction risk score:

| Score | Decision | Settlement |
| --- | --- | --- |
| `[0, 0.40)` | `APPROVED` | Settles as `COMPLETED`. |
| `[0.40, 0.60)` | `CONFIRMATION_REQUIRED` | No movement until explicit confirmation. |
| `[0.60, 0.80)` | `OTP_REQUIRED` | No movement until OTP verification succeeds. |
| `[0.80, 1]` | `REJECTED` | Never settles. |

FastAPI scoring occurs before Java enters its ledger transaction. Java rechecks idempotency and balances under account locks. Same-key/same-payload replay returns the original payment; a payload mismatch returns HTTP 409. ML outage evidence is fail-safe and cannot silently approve. Confirmation, OTP, and admin actions are server-side; OTP settlement consumes the OTP and locks payment/account rows in one transaction.

## OTP and review routes

| Method | Route | Purpose |
| --- | --- | --- |
| POST | `/api/demo/payments/{id}/confirm` | Explicit confirmation for the warning band. |
| GET | `/api/demo/payments/{id}/otp` | OTP expiry, resend timer, and attempts remaining. |
| POST | `/api/demo/payments/{id}/otp/resend` | Resend after the 60-second cooldown. |
| POST | `/api/demo/payments/{id}/otp/verify` | Verify one 6-digit, 5-minute OTP; five wrong tries invalidate it. |
| GET | `/api/demo/dev-outbox/{id}` | Demo-profile local in-memory OTP message for walkthroughs. |
| GET/PATCH | `/api/admin/fraud-cases` | Admin review; requires `SECUREPAY_ADMIN_KEY` via `X-Admin-Key`, fails closed with 403. |

The local OTP outbox/console is a simulation sink, not SMTP or a real email delivery integration. Admin role seed data is demo metadata; the configured admin key remains the endpoint authorization check.

## Verification

From the repo root, run `python -m pytest ml/tests -v` and `node --check backend/src/main/resources/static/app.js`. Use JDK 25 for the backend (`backend/pom.xml`, Docker build, and CI are aligned to Java 25), then from `backend/` run `./mvnw -o clean test` (Windows: `.\mvnw.cmd -o clean test`). The POM configures Mockito's agent for the JDK 25 test JVM.
