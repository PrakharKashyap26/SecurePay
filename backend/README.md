# SecurePay backend

This Spring Boot service owns the simulated account and beneficiary references, admin-key authorization boundary, ledger locks, idempotency, policy decisions, and audit logs. It calls the local FastAPI service for transaction risk evidence. No real payment rails are used.

## Decisions and payment safety

`RiskPolicy` applies exact half-open bands: `<0.40` approves and settles; `[0.40,0.60)` requires explicit confirmation; `[0.60,0.80)` requires email OTP; `>=0.80` rejects and never settles. A paid, approved request is stored with status `COMPLETED`. Confirmation and successful OTP verification are separate server-side operations.

The OTP is a six-digit CSPRNG value stored as a salted SHA-256 hash, valid for five minutes, limited to five incorrect attempts, and protected by a 60-second resend cooldown. It is single-use. The default local implementation writes to an in-memory development outbox and console; it has no SMTP secrets or external email transport. `GET /api/demo/dev-outbox/{id}` is available only when the demo fixture flag is enabled.

FastAPI scoring runs before ledger locks are acquired. Java rechecks the idempotency key and available balance inside the ledger transaction. Same key plus same account/beneficiary/amount returns the original payment; payload mismatch returns HTTP 409. ML errors fail safely and never silently approve. URL/QR evidence stays separate from transaction fraud evidence.

## Demo and profiles

`DemoSeed` is gated to `demo`, `dev`, and `test`. It idempotently seeds `SP100284`, `SP100619`, low-history `SP100843`, merchant `SP300001`, counterparties, prior payment history, reviewer role metadata, and one rejected-band review example. The seeded reviewer row is not authentication: admin endpoints still require `SECUREPAY_ADMIN_KEY` via `X-Admin-Key`, and return 403 when unset or invalid. A rejected-band case cannot be approved from the review queue.

The fixture walkthrough accepts only explicit 35%, 55%, 65%, 75%, and 85% scenarios. Normal score requests default to `fixture_mode=false`; fixture responses are labeled `DEMO_FIXTURE_ONLY` and do not represent ML metrics. FastAPI `/v1/score` returns transaction scoring. `/v1/assess` adds separate URL/QR fields. See [`../contracts/integration_guide.md`](../contracts/integration_guide.md) for request/response fields and routes.

## Start locally

Use JDK 25, matching `pom.xml`, the Docker build, and CI. The demo profile starts H2 on port 8080:

```powershell
cd backend
$env:JAVA_HOME = "$env:ProgramFiles\Java\jdk-25"
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
$env:FRAUD_SERVICE_URL = "http://127.0.0.1:8000"
.\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=demo"
```

Start FastAPI from the repository root in another terminal:

```powershell
$env:SECUREPAY_MODEL_DIR = "ml/artifacts/<run_id>"
python -m uvicorn ml.service.app:app --host 127.0.0.1 --port 8000
```

For PostgreSQL, configure `SPRING_DATASOURCE_URL`, `SPRING_DATASOURCE_USERNAME`, and `SPRING_DATASOURCE_PASSWORD`, then start without the demo profile. Do not put credentials in source control.

## Tests

From `backend/`, use `.\mvnw.cmd -o clean test` on Windows or `./mvnw -o clean test` on Unix, with JDK 25 selected. Mockito's test agent and JVM options are configured in the POM, so no shell preload is needed. The repository workflow uses the same Java version.
