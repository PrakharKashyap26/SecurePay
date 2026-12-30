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

## 2. ML Outage Fail-Safe Behavior
1. In **Terminal 1**, press `Ctrl+C` to stop FastAPI.
2. Re-submit a payment in `POST /api/demo/payments` (new `Idempotency-Key`).
3. **Expected result (verified by `FraudIntegrationTest`):**
   - `HttpFraudScoringClient` times out (`200 ms` connect / `500 ms` read).
   - `HttpFraudScoringClient` returns risk evidence with `model_version = "FALLBACK_UNAVAILABLE"` and reason code `ML_SERVICE_TIMEOUT`.
   - The authoritative Java policy applies the `>=80%` band and saves **`REJECTED`**.
   - **Zero balance movement** in H2/PostgreSQL; the fallback never silently approves.
   - Never silently approves on outage.
4. Restart Terminal 1. The pre-seeded rejected-band review example can be inspected and rejected in the admin queue; admin review cannot approve a rejected-band payment.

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
- **Python (`python -m pytest ml/tests -v`):** **`19/19` passed** (leakage, cold-start, tie-bucket replay, QR/URL separation, fixtures, validation, latency smoke)
- **Spring Boot (`cd backend; .\mvnw.cmd -o clean test`):** **`18/18` passed** (four policy bands/boundaries, confirmation, OTP expiry/lockout/cooldown/replay/no-early-debit, idempotency, timeout fallback, fail-closed admin auth)
- **Live FastAPI Smoke:** `GET /v1/health` OK, `GET /v1/model` OK, `POST /v1/score` **`5/5` passed** (~9–13 ms warm latency)

The IEEE-CIS and synthetic figures above refer to dated artifacts and are not a fresh training run in this finalization. Synthetic metrics are demonstration-only; do not present them as generalization evidence.

---

## 4. Likely Viva Questions (Short Answers)
- **Why decouple ML into FastAPI?** Independent versioning/scaling; Java/PostgreSQL remains the authoritative ledger and never lets ML mutate balances directly.
- **Why PR-AUC instead of accuracy?** Fraud is `1.5–3.5%`; predicting "all legitimate" gets `96.5%+` accuracy while catching zero fraud.
- **How did you prevent data leakage?** Strictly chronological splits, past-only rolling features (`t < current_t`), train-only scalers/encoders, frozen untouched test set, and automated future-perturbation `pytest` assertions.
