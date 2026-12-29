# MachineCare — Cloud Predictive Maintenance Platform

> **Disclaimer (Simulated Data & Sample Docs):** All ML metrics, sensor readings, and replay data use **NASA C-MAPSS FD001 — simulated jet engine run-to-failure sensor data**. Maintenance Q&A documents in `data/docs/` are **SAMPLE** educational documents created for this demo project — they are **not** real engine procedures or certified safety limits.

MachineCare predicts **Remaining Useful Life (RUL)** from turbofan sensor snapshots, classifies health status (`healthy`, `warning`, `critical`), explains each prediction with **exact built-in TreeSHAP feature contributions**, logs predictions to **Neon Postgres + `pgvector`**, and answers maintenance questions strictly from retrieved document excerpts with citations (or replies `"not found"`).

---

## Architecture

```mermaid
flowchart LR
    User["User / Any Device"] --> UI["Streamlit Dashboard (Streamlit Community Cloud)"]
    UI -->|"HTTPS + X-API-Key (st.secrets)"| API["FastAPI API (Cloud Run: min 0, max 1)"]

    subgraph Offline["Offline Training (CPU)"]
        Raw["NASA C-MAPSS FD001 (Simulated)"] --> Cap["RUL cap = 125"]
        Cap --> Split["Engine-wise Split (80/20)"]
        Split --> Eval["Baseline vs RF vs XGBoost -> test_FD001"]
        Eval --> Art["models/v1/model.json + metadata.json"]
    end

    Art -->|"Baked into slim image"| API
    API --> Predict["/predict (xgboost-cpu + pred_contribs)"]
    API --> History["/history (paginated)"]
    API --> Health["/health (no auth, no Gemini)"]
    API --> Ask["/ask (grounded RAG)"]

    Predict --> DB["Neon Postgres + pgvector"]
    History --> DB
    Ask --> DB
    Ask --> Gemini["Gemini API (gemini-embedding-001 + gemini-2.5-flash)"]
    Secrets["GCP Secret Manager"] -.->|"Injected at runtime"| API
    GH["GitHub Actions (WIF, no key files)"] -->|"pytest -> slim Docker -> cleanup policy -> deploy"| AR["Artifact Registry"]
    AR --> API
```

---

## Key Design Decisions

| Decision | Why |
| :--- | :--- |
| **Cap training RUL at 125** | Early engine cycles stay sensor-flat; capping prevents wasting model capacity on noisy healthy cycles. |
| **Split by `engine_id` (0 overlap)** | Random row splits leak cycles of the same engine across train and validation. |
| **No tuning on `test_FD001`** | Model selection used engine-wise validation only; `test_FD001` + `RUL_FD001` ran once for final reporting. |
| **`xgboost-cpu` + `pred_contribs=True`** | XGBoost won validation; built-in TreeSHAP matches `shap.TreeExplainer` (`max_abs_diff = 0.0`) without shipping `shap` inside Docker. |
| **Split requirements files** | `requirements-api.txt` (Cloud Run), `src/dashboard/requirements.txt` (Streamlit Cloud), `requirements-train.txt` (local training with `shap`/`matplotlib`). |
| **Global daily quota in Postgres** | Atomic `INSERT ... ON CONFLICT ... WHERE request_count < limit` prevents visitors from exhausting free tiers. |
| **WIF + Secret Manager (no key files)** | GitHub Actions exchanges short-lived OIDC tokens for temporary GCP credentials; zero static JSON keys. |

---

## Real Measured Metrics (Model `v1` — Simulated FD001)

Data checksums and source URLs are recorded in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).

- **Split:** 80 train engines / 20 validation engines (`GroupShuffleSplit`, `random_state=42`, **0 shared engines**).
- **Features kept (17):** `op_setting_1`, `op_setting_2`, `sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21`.
- **Constant features dropped on train split (7):** `op_setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.

### Engine-wise Validation (Model Selection)
| Model | Val RMSE | Val MAE | Train RMSE |
| :--- | ---: | ---: | ---: |
| `mean_baseline` | 41.7208 | 36.9298 | 41.6611 |
| `random_forest_d10` | 17.0125 | 12.4067 | 15.5815 |
| `random_forest_d15` | 17.0121 | 12.3186 | 11.2996 |
| `xgboost_d4` | 16.8837 | 12.2343 | 16.9602 |
| **`xgboost_d5` (winner)** | **16.7852** | **12.0821** | 16.0234 |

### Final Evaluation (`test_FD001` last cycle vs `RUL_FD001`, 100 engines)
| Target | Model | RMSE | MAE |
| :--- | :--- | ---: | ---: |
| Raw `RUL_FD001` | `mean_baseline` | 43.0670 | 35.9000 |
| Raw `RUL_FD001` | **`xgboost_d5`** | **17.8461** | **13.0536** |
| Capped@125 `RUL_FD001` | `mean_baseline` | 41.9418 | 34.8300 |
| Capped@125 `RUL_FD001` | **`xgboost_d5`** | **16.8520** | **11.9836** |

Artifact: `models/v1/model.json` (**1,051.05 KB**).  
SHAP vs XGBoost `pred_contribs=True`: `max_abs_diff = 0.0`, `max_additivity_error = 0.000114`.

### Top 5 Global SHAP Drivers
1. `sensor_11` (`mean |SHAP| = 9.3022`) — Static pressure at HPC outlet (Ps30)
2. `sensor_9` (`mean |SHAP| = 7.1303`) — Physical core speed (Nc)
3. `sensor_4` (`mean |SHAP| = 4.8442`) — Total temperature at LPT outlet (T50)
4. `sensor_12` (`mean |SHAP| = 4.4988`) — Ratio of fuel flow to Ps30 (phi)
5. `sensor_14` (`mean |SHAP| = 4.2180`) — Corrected core speed (NRc)

### Critical-Class Evaluation (`RUL <= 20` cycles — NO tuning on test)
| Split | Support (Crit / Non-crit) | Recall | Precision | F1 | Confusion Matrix (`TP/FN/FP/TN`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Validation (all cycles, `n=4,070`) | 420 / 3,650 | 0.8167 | 0.9295 | 0.8695 | `343 / 77 / 26 / 3,624` |
| Validation engines ever flagged critical before failure | 20 engines | **20 / 20** | — | — | 0 missed engines |
| **Test last cycle (`n=100`)** | 16 / 84 | **0.6250** | **0.9091** | **0.7407** | `10 / 6 / 1 / 83` |

**Missed critical test engines (6):**
- Engine 20: true `16`, pred `21.76` (`warning`, `+5.76`)
- Engine 24: true `20`, pred `27.46` (`warning`, `+7.46`)
- Engine 31: true `8`, pred `20.92` (`warning`, `+12.92`)
- Engine 36: true `19`, pred `23.38` (`warning`, `+4.38`)
- **Engine 41: true `18`, pred `65.60` (`healthy`, `+47.60`)**
- Engine 92: true `20`, pred `22.70` (`warning`, `+2.70`)

**False alarm test engines (1):** Engine 49 (true `21`, pred `11.93`).

### Drift Check (Replay Sample, 598 rows vs `train_FD001`)
`overall_status = drift_warning` (`alerts = 0`, `warnings = 8`, `0.00%` out of training range). Top shift: `sensor_12` (`abs_z_shift = 0.5861`). This is expected because `test_FD001` trajectories stop prior to failure.

---

## Health Thresholds (Project Heuristics)
- `healthy`: `predicted_rul > 50` cycles
- `warning`: `20 < predicted_rul <= 50` cycles
- `critical`: `predicted_rul <= 20` cycles

---

## Honest Limitations
1. **Simulated data only:** FD001 models a single sea-level operating condition and single fault mode (HPC degradation) — real engines have multiple regimes, faults, and sensor noise.
2. **Single-cycle snapshots:** Model `v1` does not use rolling windows or sequence models (LSTM/TCN), contributing to misses like Engine 41 (`+47.6` cycle error).
3. **Sample RAG corpus:** Maintenance docs are educational samples, not real OEM manuals. Live 20-question RAG accuracy requires your `GEMINI_API_KEY` and `DATABASE_URL` (`python -m src.rag.eval_rag`).
4. **In-memory latency metrics:** `/metrics` stores latency/error counters per Cloud Run instance (resets on cold start); persistent daily usage quotas live in Postgres `daily_usage`.
5. **Cold starts:** `min-instances=0` keeps Cloud Run free but adds several seconds of startup latency after idle periods.
6. **Gemini free-tier privacy:** Inputs sent to the Gemini API free tier may be used by Google to improve products — do not send sensitive/real industrial data.

---

## Local Setup & Tests

```powershell
# Optional: move outside OneDrive to C:\projects\machinecare
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-train.txt -r requirements-dev.txt

# Run unit & mocked integration tests
.venv\Scripts\python.exe -m pytest -v

# Check drift on replay sample
.venv\Scripts\python.exe -m src.ml.drift --input data/sample/test_fd001_replay_sample.csv

# Run API locally (set .env variables first; never commit .env)
.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload

# Run dashboard locally
.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

---

## Cost Notes (Stay Within Free Tiers)
- **Neon Postgres (`pgvector`):** Free tier (0.5 GB storage, auto-suspend, no card required).
- **Gemini API (`gemini-embedding-001` + `gemini-2.5-flash`):** Free tier via Google AI Studio (do **not** enable paid billing; hitting quota returns HTTP `429`).
- **Streamlit Community Cloud:** Free public hosting; secrets live in `st.secrets`.
- **Google Cloud Run (`min=0, max=1`, 512 MiB, 1 CPU):** Free tier covers 2M requests/month, 180k vCPU-s, 360k GiB-s. ⚠️ **Requires a billing account attached to enable GCP APIs.**
- **Artifact Registry:** 0.5 GB free tier — apply `infra/ar-cleanup-policy.json` to keep only the latest 2 tagged images and delete untagged images after 1 day.
- **Secret Manager:** Free tier covers 6 active secret versions and 10k access operations/month (we use 3 secrets).
- **GitHub Actions:** Free tier (unlimited minutes on public repos, 2,000/mo on private repos).
