# SecurePay Presentation Demo Cheatsheet (BCS586)

## 1. Exact 2-Terminal Startup Commands

### Terminal 1 — Python FastAPI Fraud Scoring Service (INR Demo Model)
```powershell
$env:SECUREPAY_MODEL_DIR = "ml\artifacts\synthetic_inr_20261229T165113Z"
uvicorn ml.service.app:app --host 127.0.0.1 --port 8000
```
Quick check:
```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/health
```

### Terminal 2 — Spring Boot Backend (Standalone H2 `demo` Profile)
```powershell
cd backend
$env:FRAUD_SERVICE_URL   = "http://127.0.0.1:8000"
$env:SECUREPAY_ADMIN_KEY = "<choose-a-local-demo-key>"
.\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=demo"
```
*(In Terminal 3, set the same `$env:SECUREPAY_ADMIN_KEY` before running `.\docs\DEMO_SCRIPT.ps1`.)*

---

## 2. How to Demo the ML Outage Fail-Safe Fallback
1. In **Terminal 1**, press `Ctrl+C` to stop FastAPI.
2. Re-submit a payment in `POST /api/demo/payments` (new `Idempotency-Key`).
3. **Expected result (verified by `FraudIntegrationTest`):**
   - `HttpFraudScoringClient` times out (`200 ms` connect / `500 ms` read).
   - Payment is saved as **`ON_HOLD`** (`recommendedAction = HOLD`, `riskBand = HIGH`).
   - **Zero balance movement** in H2/PostgreSQL.
   - `fraud_assessments` persists `model_version = "FALLBACK_UNAVAILABLE"` and reason code `ML_SERVICE_TIMEOUT`.
   - Never silently approves on outage.
4. Restart Terminal 1 and resolve the `PENDING` case via `PATCH /api/admin/fraud-cases/{id}` with `X-Admin-Key`.

---

## 3. Verified Q&A Metrics Block

### Public Benchmark — IEEE-CIS (`run_20261229T162407Z`, 590,540 rows, USD)
- Chronological split: `354,324` train | `118,108` val (`59,054` cal + `59,054` thr) | `118,108` frozen test (`3.44%` fraud)
- **Arm C (Platt-calibrated Random Forest + `0.05` anomaly blend):**
  - Test **PR-AUC:** `0.1500` (vs. Arm A txn-only LR `0.1302`)
  - Test **ROC-AUC:** `0.7653` (vs. Arm A `0.7428`)
  - Test **F1:** `0.2431` | **FPR:** `0.0480` | **Brier:** `0.0311` | **Recall @ ~5% FPR:** `0.3248`
  - **Cold-start recall:** `0.2500` (restored from `0.00%` after fixing calibrator selection)
- **Joint Multi-Domain LightGBM (`joint_multi_domain_20261229T165117Z`):** `PR-AUC=0.1522`, `ROC-AUC=0.7698` on `ieee_cis` with per-domain Platt calibration.

### Demo Model — `synthetic_inr_20261229T165113Z` (**DEMO ONLY — Not a Real-World Benchmark**)
- Synthetic 400-user, 90-day INR wallet dataset (48,524 rows, `1.55%` fraud across takeover, velocity burst, odd-hour new recipient).
- Used strictly to demonstrate personalized INR scoring (routine ₹15,000 merchant `APPROVE` vs. anomalous ₹15,000 student `REJECT` with plain-language reason codes).

### Automated Test Results
- **Python (`pytest ml/tests -v`):** **`9/9` passed** (leakage, cold-start, JSON Schema, determinism, `422` validation, latency smoke)
- **Spring Boot (`cd backend; .\mvnw.cmd test -o`):** **`13/13` passed** (atomic debit/credit, idempotency, `ON_HOLD` zero-mutation, `ADMIN` resolution, timeout fallback)
- **Live FastAPI Smoke:** `GET /v1/health` OK, `GET /v1/model` OK, `POST /v1/score` **`5/5` passed** (~9–13 ms warm latency)

---

## 4. Likely Viva Questions (Short Answers)
- **Why decouple ML into FastAPI?** Independent versioning/scaling; Java/PostgreSQL remains the authoritative ledger and never lets ML mutate balances directly.
- **Why PR-AUC instead of accuracy?** Fraud is `1.5–3.5%`; predicting "all legitimate" gets `96.5%+` accuracy while catching zero fraud.
- **How did you prevent data leakage?** Strictly chronological splits, past-only rolling features (`t < current_t`), train-only scalers/encoders, frozen untouched test set, and automated future-perturbation `pytest` assertions.
