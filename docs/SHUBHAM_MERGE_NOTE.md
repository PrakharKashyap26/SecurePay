# Shubham ZIP reconciliation note

The root `securepay-master.zip` was inspected with the ZIP directory reader and staged at `%TEMP%\securepay-shubham-stage\securepay-master` before repository edits. The staged archive was treated as source only; no `.pkl` or other serialized model file was loaded. Dataset archives and CSVs remain ignored.

## Kept from the current SecurePay tree

- `backend/src/main/java/com/securepay/demo/DemoWalletService.java` remains the payment orchestration entry point because it already contains payload-fingerprint idempotency conflict handling, past-only history construction, FastAPI scoring, fraud assessment persistence, and audit notifications. Scoring now finishes before entering the ledger transaction; idempotency and balance are rechecked under lock before any settlement.
- `AdminFraudCaseController`, the existing admin audit path, typed ML client, and FastAPI service remain active.
- `backend/src/main/resources/static/index.html`, `app.js`, and `styles.css` remain the browser console base. They include the existing risk review queue and ML health behavior; the UI has been extended with explicit policy walkthroughs and confirmation/OTP workflows.
- Existing ML behavioral replay, BankSim artifacts, PhiUSIIL offline URL scoring, and QR parser remain active. URL/QR output is separate from transaction probability.

## Staged but not copied from the ZIP

- The ZIP's root-level Spring source layout (`src/`, `pom.xml`) was not overlaid because this repository owns the `backend/` module and already contains newer fraud-scoring, idempotency, admin, and assessment contracts.
- The archive's duplicate wallet/demo controller and service, including its simpler payment path, were not copied over the current implementations; replacing them would drop the current HTTP 409 idempotency contract and ML outage handling.
- Its duplicate seed runner was not copied. `DemoSeed` is kept in `backend/` and now seeds deterministic demo identities, wallets, counterparties, and history only under `demo`, `dev`, or `test` profiles.
- The archive's `banking.js`, `wallet.mjs`, and duplicate static page/styles were not selected as the console entry point. The current `app.js` and HTML retain fraud review and ML health features. Useful account/beneficiary interaction is covered by the new form on the current page.
- Any archive-local alternate route/schema names were left staged and are not active API contracts. `/api/demo/*`, `/api/admin/fraud-cases`, and the existing FastAPI routes remain canonical.

## Added policy contract

The Java backend is authoritative for `[0,.40) APPROVED`, `[.40,.60) CONFIRMATION_REQUIRED`, `[.60,.80) OTP_REQUIRED`, and `[.80,1] REJECTED`. The ML fixture flag is off by default and labels fixture responses `DEMO_FIXTURE_ONLY`; it does not alter training data or benchmark metrics. OTP hashes are salted SHA-256 values; codes use an in-memory local outbox and console sink, and the outbox inspection route is exposed only when demo fixtures are enabled.
