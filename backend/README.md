# SecurePay backend

SecurePay is an academic digital-wallet simulation. It uses fictional users, balances, and recipients; it does not connect to real payment rails.

## Architecture

The Spring Boot service owns the simulated ledger and payment policy. It calls the stateless FastAPI model at `POST /v1/score`, records the risk score, reason codes, and model version, and applies one of four outcomes: `APPROVE`, `STEP_UP`, `HOLD`, or `REJECT`. Only `APPROVE` moves funds immediately. Step-up and held payments leave balances unchanged pending verification or review. ML timeout, invalid response, or outage falls back to `HOLD`.

Payment requests accept an `Idempotency-Key` header (or `idempotencyKey` in the body). Repeating the same key and same payment returns the original payment. Reusing a key for a different account, recipient, or amount returns HTTP `409 Conflict`.

Admin review endpoints are under `/api/admin/fraud-cases` and `/api/admin/fraud-cases/audit-logs`. Set `SECUREPAY_ADMIN_KEY` and send it as `X-Admin-Key`; requests fail closed with `403` if the configured key is blank or missing from the request.

## Start the services

Start FastAPI from the repository root after training or restoring a local artifact. Choose the run ID from `ml/artifacts/registry.json` (for example, `active_models.demo_inr`) and point directly to that run directory:

```powershell
$env:SECUREPAY_MODEL_DIR = "ml/artifacts/<run_id>"
python -m uvicorn ml.service.app:app --host 127.0.0.1 --port 8000
```

Then, in a second terminal, start Spring Boot with the persistent H2 demo profile:

```powershell
cd backend
$env:FRAUD_SERVICE_URL = "http://127.0.0.1:8000"
.\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=demo"
```

For PostgreSQL, start a local database named `securepay`, set the following environment variables, and omit the demo profile:

```powershell
cd backend
$env:SPRING_DATASOURCE_URL = "jdbc:postgresql://localhost:5432/securepay"
$env:SPRING_DATASOURCE_USERNAME = "<database-user>"
$env:SPRING_DATASOURCE_PASSWORD = "<database-password>"
$env:FRAUD_SERVICE_URL = "http://127.0.0.1:8000"
.\mvnw.cmd spring-boot:run
```

The default Spring datasource is PostgreSQL. `demo` uses a local H2 file under `backend/data/`. The `test` profile uses isolated in-memory H2.

## API routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET, POST | `/api/demo/accounts` | List or create simulated accounts |
| GET, POST | `/api/demo/beneficiaries` | List or add fictional recipients |
| GET, POST | `/api/demo/payments` | List or score and record simulated payments |
| GET | `/api/demo/payments/{id}` | View a payment receipt |
| GET | `/api/demo/notifications` | List notices |
| GET | `/api/admin/fraud-cases` | List fraud cases; requires admin key |
| PATCH | `/api/admin/fraud-cases/{id}` | Resolve a case; requires admin key |
| GET | `/api/admin/fraud-cases/audit-logs` | View admin audit logs; requires admin key |

The FastAPI contract and service routes are documented in [`../contracts/integration_guide.md`](../contracts/integration_guide.md). Run backend tests from `backend/` with `./mvnw test -o` (Windows: `./mvnw.cmd test -o`).
