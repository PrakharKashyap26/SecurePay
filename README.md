# SecurePay

SecurePay is a college project demonstrating a simulated wallet, a separate fraud-risk API, and a versioned multi-dataset ML pipeline. All balances, users, and transactions are fictional. There are no live payment rails.

## Repository layout

- `backend/` — Spring Boot wallet, risk-adaptive payment handling, admin case review, and H2/PostgreSQL configuration.
- `ml/` — FastAPI scoring service, feature engineering, training pipeline, tests, and demo requests.
- `contracts/` — versioned request/response schema and integration notes.
- `data/sources/` — local training data; IEEE-CIS CSVs are gitignored.
- `ml/artifacts/` — local trained model runs; `.joblib` files are gitignored.

## Fresh clone: install Python dependencies

Use Python 3.11 or later. From the repository root:

```powershell
python -m pip install fastapi uvicorn joblib numpy pandas scikit-learn lightgbm pyyaml
```

## Get IEEE-CIS data and train

IEEE-CIS is distributed through the Kaggle competition. Accept the competition rules and configure the Kaggle CLI credentials first. Then download and extract the files into the ignored source folder:

```powershell
python -m pip install kaggle
New-Item -ItemType Directory -Force data/sources/ieee_cis | Out-Null
kaggle competitions download -c ieee-fraud-detection -p data/sources/ieee_cis
Expand-Archive -Force data/sources/ieee_cis/ieee-fraud-detection.zip data/sources/ieee_cis
```

The training pipeline expects `train_transaction.csv` and `train_identity.csv` there. Test CSVs can also be present. For a synthetic-only dataset, generate the CSV and demo payloads instead:

```powershell
python -m ml.data.generate_synthetic_users
```

That command writes the synthetic training CSV to `data/sources/synthetic_inr/synthetic_events.csv`, the path used by the manifest. Train the enabled datasets and regenerate ignored model artifacts with:

```powershell
python -m ml.pipelines.train_all
```

Use `python -m ml.pipelines.train_all --retrain-all` to retrain every available dataset, including IEEE-CIS. The active model IDs are recorded in `ml/artifacts/registry.json`; local run folders contain the `.joblib` artifacts and are intentionally not pushed.

## Start the services

Start FastAPI from the repo root. Replace `<run_id>` with the selected run ID from `active_models` in the registry, such as `demo_inr`’s run:

```powershell
$env:SECUREPAY_MODEL_DIR = "ml/artifacts/<run_id>"
python -m uvicorn ml.service.app:app --host 127.0.0.1 --port 8000
```

In another terminal, start Spring Boot with the persistent local H2 demo profile:

```powershell
cd backend
$env:FRAUD_SERVICE_URL = "http://127.0.0.1:8000"
.\mvnw.cmd spring-boot:run "-Dspring-boot.run.profiles=demo"
```

For PostgreSQL, create a local `securepay` database, set datasource variables, and omit the demo profile:

```powershell
cd backend
$env:SPRING_DATASOURCE_URL = "jdbc:postgresql://localhost:5432/securepay"
$env:SPRING_DATASOURCE_USERNAME = "<database-user>"
$env:SPRING_DATASOURCE_PASSWORD = "<database-password>"
$env:FRAUD_SERVICE_URL = "http://127.0.0.1:8000"
.\mvnw.cmd spring-boot:run
```

Spring Boot defaults to PostgreSQL. The `demo` profile uses an H2 file under `backend/data/`. Admin fraud-case routes require `SECUREPAY_ADMIN_KEY` and the `X-Admin-Key` header; they fail closed when no key is configured.

## Verify

```powershell
python -m pytest ml/tests -v
cd backend
.\mvnw.cmd test -o
```

Backend tests use H2. If Mockito runtime attach is blocked on a Windows JDK, start the JVM with the locally installed Mockito agent (the test suite does not require network access):

```powershell
$env:JDK_JAVA_OPTIONS = '-javaagent:"<path-to-m2>\org\mockito\mockito-core\5.23.0\mockito-core-5.23.0.jar"'
.\mvnw.cmd test -o
Remove-Item Env:JDK_JAVA_OPTIONS
```

See [`backend/README.md`](backend/README.md) for the backend routes and [`contracts/integration_guide.md`](contracts/integration_guide.md) for the scoring contract.
