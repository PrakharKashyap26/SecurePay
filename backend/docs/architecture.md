# SecurePay architecture

## Components

The repository is a monorepo with two runtime services. `backend/` is the Spring Boot wallet and simulated ledger. `ml/service/` is the stateless FastAPI fraud-scoring service. The browser console is served by Spring Boot from `src/main/resources/static/`; it has no separate build step. The PowerShell launch script starts the local demo services.

```mermaid
flowchart LR
  B[Browser console] -->|HTTP| J[Spring Boot backend]
  J -->|POST /v1/score| F[FastAPI ML service]
  J --> L[(Wallet ledger)]
  J --> A[(Fraud assessment and audit records)]
```

The Spring service owns payment state and balance changes. FastAPI returns a score, action recommendation, model version, and reason codes; it has no ledger authority. The backend uses the response to select `APPROVE`, `STEP_UP`, `HOLD`, or `REJECT`. A scoring outage, timeout, or malformed response fails closed to `HOLD`.

## Local profiles

The backend listens on `127.0.0.1:8080` by default, and the ML service listens on `127.0.0.1:8000`. FastAPI CORS allows the browser origins `http://127.0.0.1:8080` and `http://localhost:8080`. The Spring `demo` profile uses a local H2 file; the default profile is configured for PostgreSQL. Tests use isolated H2.

## Payment and review flow

The backend performs an idempotency lookup before scoring. A matching replay returns the original payment. Reusing a key with a different account, beneficiary, or amount is rejected with HTTP 409. Only an approved payment immediately debits the source and credits the recipient. Step-up, held, and rejected payments do not move funds. An administrator can resolve an eligible held case; the payment, assessment, and audit records are updated transactionally.

Admin fraud-case endpoints require `SECUREPAY_ADMIN_KEY` in the `X-Admin-Key` header. An absent or blank configured key fails closed with HTTP 403. No administrator secret is embedded in the repository.

## Relationship to the separate wallet proposal

The Shubham feature branch introduced another wallet schema (`sp_*`), a JWT identity model, and a mock scorer/QR scanner service. Those runtime components are not part of this path-mapped integration: they replace or duplicate current ledger, frontend, and ML contracts and cannot be copied in without a separate migration and product integration. The current demo and scoring contract remain authoritative.
