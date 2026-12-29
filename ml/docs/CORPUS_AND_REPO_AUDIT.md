# SecurePay ML Layer — Corpus & Repository Audit

**Date:** 2026-12-29  
**Project:** SecurePay (BIT CSE BCS586 Minor Project, 2026–2027)  
**Target Architecture:** Modular monolith backend (Java / Spring Boot + PostgreSQL, planned) decoupled from a Python / FastAPI fraud-scoring service.

> **Evidence Note:** All benchmark metrics quoted from reviewed papers below are **attributed claims from those studies**, not independently reproduced or verified ground truth. Local reproducible measurements will live strictly in `ml/artifacts/<run_id>/`.

---

## 1. Existing Repository Inventory & Triage

| Path | Category | Count / Size | Triage | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `2024/` | Research corpus (PDFs) | 7 PDFs (~8.0 MB) | **Keep** | Clean chronological source for 2024 baseline studies. |
| `2025/` | Research corpus (PDFs) | 6 PDFs (~8.0 MB) | **Keep** | Clean chronological source for 2025 hybrid/UPI/chatbot studies. |
| `2026/` | Research corpus (PDFs) | 5 PDFs (~3.1 MB) | **Keep** | Clean chronological source for 2026 explainable/quishing/PaySim baselines. |
| `dump/` | Research corpus dump | 25 PDFs (~32.6 MB) | **Quarantine / Deduplicate** | 16 PDFs are exact MD5 duplicates of `2024/`–`2026/`. **9 PDFs exist only here** (`AI-Assisted_Security_Monitoring...`, `Anomaly_Detection_in_Logs_Using_Deep_Learning.pdf`, `Credit_Card_Fraud_Detection_Using_Machine_Learning_Techniques.pdf`, `Credit_Card_Fraud_Detection_Using_State-of-the-Art...`, `Current_Time_Series_Anomaly_Detection_Benchmarks...`, `Detection_of_Phishing_Link_and_QR_Code...`, `FRAUD-X...`, `Fraud_Detection_in_Mobile_Payments_Utilizing_Process_Behavior_Analysis.pdf`, `Zero-Trust_and_Behaviour-Based...`). Move unique ones into year folders before removing `dump/`. Note `2024/Anomaly_Detection_in_Logs_Using_Deep_Learning_copy.pdf` differs by MD5 from `dump/Anomaly_Detection_in_Logs_Using_Deep_Learning.pdf` (re-saved copy). |
| `IEEE-CIS/` | Kaggle dataset + legacy demo | 5 CSVs (~1.29 GB), `train_securepay.py`, `app.py` | **Reuse (data) / Quarantine (scripts)** | Raw CSVs (`train_transaction.csv`, `train_identity.csv`, etc.) are valid card-not-present research data with `TransactionDT` and `isFraud`. However, `train_securepay.py` fits Platt calibration **on the same validation predictions it evaluates** (mild calibration optimism) and uses global/static features without explicit user-relative rolling windows or a FastAPI contract. `app.py` is a standalone Streamlit demo only. Do **not** overwrite or delete; supersede with `ml/`. |
| `Litrature survey report/` | Academic docs & blueprints | 8 DOCX, 3 PDF, 1 PPTX | **Keep (Archive drafts)** | `SecurePay_Full_Project_Context_and_20_Day_Plan.pdf` (13 pp.) is the authoritative requirements blueprint. `IEEE_Research_Paper_Banking_Fraud_Anomaly_Detection_BIT.pdf` and `Literature Survey on Machine Learning...pdf` contain the 14-paper survey and 2026 baseline audit notes. Five iterative `Literature_Survey_Final_Report_SecurePay*.docx` versions should be consolidated outside active ML code. |
| `ppt/` | Presentations & synthesis | 3 PPTX, 2 PDF | **Keep** | `Financial Fraud Detection and Virtual Assistant Technologies... (2024–2026).pdf` (17 pp.) contains the full chronological synthesis. `SecurePay_Full_Project_Context_and_20_Day_Plan.pdf` is an exact MD5 duplicate of the copy in `Litrature survey report/`. |
| `miniprojchat/Let-s-play-flame/` | Prior prototypes (external repo) | `chat.ipynb`, `test_fraud_detection.ipynb`, `FLAMESgame.py`, `README.md` | **Reuse (design ideas) / Quarantine (`FLAMESgame.py`)** | `chat.ipynb` has useful plain-language formatter, enum contracts, and safety-guardrail patterns. `test_fraud_detection.ipynb` contains Colab PaySim experiments (not locally reproducible without Kaggle auth). `FLAMESgame.py` is an unrelated workshop game and should be deleted or moved out of this repo. |
| `rendered_report/` | Empty directory | 0 files | **Delete / Ignore** | Empty artifact folder. |

---

## 2. Research Corpus Synthesis & Audit Caveats

The literature spans two overlapping sets cited across the team's reports:
1. **14 foundational IEEE papers** (`[1]`–`[14]` in the BIT survey paper): credit-card/BankSim classification (Vejalla et al., Alarfaj et al., Swathi et al.), UPI phishing/QR & multimodal fraud (Charan & Thilak, Ayuti & Manerkar), PaySim AML with threshold tuning (Doddamani et al.), hybrid AI / false-positive reduction (Mani et al., Ingle et al.), SDT + Federated Learning (Tang & Liu), FRAUD-X (Fetaji et al.), Anylog log anomaly detection (Aziz & Munir), time-series benchmark critique (Wu & Keogh), and conversational banking assistants (Sharma et al., Ullah et al.).
2. **2024–2026 chronological corpus & 4 audited 2026 conference baselines** (`[15]`–`[18]`): Latif et al. (ICACS 2026), Shivam et al. (ICAIC 2026), Huang & Wu (ICCE-Taiwan 2026), and Sk et al. (ICMSCI 2026), plus Guntupalli (WorldSUAS 2026), Deepak Kumar A et al. (ETFI 2026), and Yukti et al. (CCGE 2026).

### Key Methods, Failure Modes & Audit Caveats

| Method / Study | Attributed Claims (Unverified) | Documented Failure Mode / Audit Caveat | Design Implication for SecurePay ML |
| :--- | :--- | :--- | :--- |
| **Alarfaj et al. [2], Swathi et al. [3]** (Card, BankSim) | Acc 99.9%, F1 85.7% [2]; Test Acc 99.7% [3] | **Accuracy illusion** on skewed data; BankSim resampling collapsed F1 to ~0.31 with ~59.7–59.9% fitting issue. | Never optimize or headline accuracy. Lead with PR-AUC, Recall at FPR/queue budget, F1, Precision, and confusion matrix. |
| **Doddamani et al. [6]** (PaySim + SMOTE) | XGBoost Acc 99.88%, Prec 0.9984, Sens 0.999 | Massive synthetic oversampling (5M SMOTE rows added to 6.34M PaySim rows) risks artifact memorization and leakage if applied before splitting. | Avoid heavy synthetic oversampling; prefer class weighting, threshold optimization, and strict train-only fitting. |
| **Thar & Wai (2024)** (HMM + GBC) | Acc 96.27%, Rec 89.38%, Prec 0.12, F1 0.2118 | Severe precision collapse: ~9 of 10 fraud alerts are false positives. | Optimize operating threshold under an explicit FPR / review-queue budget. |
| **Aziz & Munir [11]** (`Anylog`) | Test Acc 93%, F1 91% | Reported BGL FPR 97% and HDFS FPR 76% alongside high aggregate accuracy — extreme false-alarm or reporting anomaly. | Always inspect raw confusion matrices alongside summary metrics. |
| **Wu & Keogh [12]** (Benchmark critique) | N/A (meta-audit) | Trivial examples, unrealistic anomaly density, mislabeled ground truth, and run-to-failure bias create an "illusion of progress." | Document dataset provenance, prevalence, chronological splits, and explicit limitations. |
| **Latif et al. [15]** (CNN+LSTM+AE+SHAP, 2026) | P 0.94, R 0.91, F1 0.93, AUC 0.99 | **Audit discrepancy:** reported CM (`TN=940, FP=10, FN=5, TP=45`) yields P=0.818, R=0.900, F1=0.857; ROC legend shows 0.96 vs. 0.99 table claim; static offline split. | Auto-compute all metrics from predictions and save exact CM + arrays in `metrics.json`. |
| **Shivam et al. [16]** (IF + XGBoost, 2026) | Acc 99.95%, P 97.22%, R 73.68%, F1 83.83% | **Audit discrepancy:** table conflicts with plotted CM (`TN=56858, FP=6, FN=17, TP=81`); ambiguous split isolation; misses ~26% of fraud. | Enforce strict chronological split boundaries and verify zero leakage with automated `pytest` assertions. |
| **Huang & Wu [17]** (RF on PaySim, 2026) | Acc 98.56%, R 99.68%, P 0.03, F1 0.07 | 1:1 balanced undersampling (5k/5k) tested on 6.35M rows produced **91,298 false positives**. | Never train with uncalibrated 1:1 undersampling for production scoring without probability calibration and FPR budgets. |
| **Deepak Kumar A et al. (2026)** | Table II: Acc 98.6%, P 95.3%, R 97.2%, F1 95.7% | **Audit discrepancy:** tiny dataset (600 rows); CM (`75 TN, 14 TP, 6 FP, 85 FN`) implies ~14% recall and ~49% accuracy. | Sanity-check sample sizes and cross-verify CM arithmetic programmatically. |
| **Guntupalli (2026)** (Cloud DB AI) | Acc 98.70%, F1 98.10%, 31 ms | Author explicitly discloses metrics are **"illustrative dummy results."** | Never cite dummy results as benchmarks; label any synthetic fallback/test data explicitly. |
| **Sk et al. [18]** (UPI Quishing, 2026) | Acc ~83–84%, R ~0.81, AUC 0.907 | Incomplete 3-modality fusion; 142/747 malicious QR codes missed; caption/citation duplicates. | Keep SecurePay core MVP focused on tabular + behavioral features; defer multimodal QR/audio out of core scope. |
| **Tang & Liu [9], Fetaji et al. [10]** | SDT+FL; FRAUD-X (+2–4% F1, 15–16 ms) | High infra/governance complexity (blockchain, federated learning) not justified for a single-node academic prototype. | Defer FL and blockchain; keep a decoupled, stateless FastAPI scoring service behind Spring Boot. |
| **Sharma [13], Ullah [14]** (Chatbots) | Bot F1 94.8%, 150 ms [13]; Disha WER 15.6%/30.9% [14] | Unsafe to grant chatbots authorization power; digit confusion on PINs/amounts. | Keep conversational UI strictly separated from payment authorization and risk policy. |

---

## 3. Exact Gaps SecurePay's ML Layer Must Address

1. **Class Imbalance Without Metric Illusions:** Handle ~0.1–3.5% fraud prevalence using class weighting and threshold tuning (not aggressive 1:1 undersampling or leakage-prone full-dataset SMOTE). Report PR-AUC, ROC-AUC, F1, Precision, Recall, FPR, confusion matrix, and alert/review-queue volume.
2. **User-Relative Behavioral Baselines (Past-Only):** A large transfer is routine for one user and anomalous for another. Engineer strictly past-only rolling features (`1h`, `24h`, `7d`, `30d` counts & sums, amount ratio & z-score vs. prior history, time since last transaction, new recipient/device indicators) with explicit **cold-start handling** when a user has no prior history.
3. **Zero Future Leakage & Verified Splits:** Use chronological `train / val / test` splits with a **frozen untouched test set**. Fit all scalers, encoders, imputers, and calibrators without touching future data or the test set. Automate leakage assertions in tests.
4. **False-Positive Friction & Risk-Adaptive Routing:** Map calibrated probabilities (`Platt` vs. `Isotonic` selected on validation Brier score) plus user-relative anomaly signals into four risk bands (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) and four proportionate actions (`APPROVE`, `STEP_UP`, `HOLD`, `REJECT`) tuned under explicit FPR / review-queue budgets.
5. **Deterministic Plain-Language Reason Codes:** Provide human-readable, deterministic reason codes explaining *why* a transaction was flagged (e.g., `HIGH_AMOUNT_VS_USER_HISTORY`, `BURST_VELOCITY_1H`, `NEW_RECIPIENT`, `NEW_DEVICE`, `COLD_START_USER`, `ELEVATED_MODEL_RISK`) to support admin review and user trust without claiming proof of fraud.
6. **Stateless Online Scoring & Safe Fallback Contract:** Support single-event online scoring from a caller-supplied `user_history_summary` so the FastAPI service has **zero coupling to PostgreSQL**. Enforce strict JSON schema validation, idempotency via `request_id`, bounded latency reporting (`latency_ms`), and an explicit safe fallback rule: **DB/ledger remains authoritative; ML outage/timeout triggers `HOLD`/`STEP_UP`, never silent `APPROVE`.**
