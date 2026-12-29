# MachineCare — Cloud Predictive Maintenance Platform

> **Disclaimer (Simulated Data & Sample Docs):** All ML metrics, sensor readings, and replay data use **NASA C-MAPSS FD001 — simulated jet engine run-to-failure sensor data**. Maintenance Q&A documents in `data/docs/` are **SAMPLE** educational documents created for this demo project — they are **not** real engine procedures or certified safety limits.

MachineCare predicts **Remaining Useful Life (RUL)** from turbofan sensor snapshots + causal 5-cycle history, classifies health status (`healthy > 50`, `warning 26–50`, `critical alert <= 25`), explains each prediction with **exact built-in TreeSHAP feature contributions**, logs predictions to **Neon Postgres + `pgvector`**, and answers maintenance questions strictly from retrieved document excerpts with citations (or replies `"not found"`).

---

## Architecture

```mermaid
flowchart LR
    User["User / Any Device"] --> UI["Streamlit Dashboard (Streamlit Community Cloud)"]
    UI -->|"HTTPS + X-API-Key (st.secrets)"| API["FastAPI API (Cloud Run: min 0, max 1)"]

    subgraph Offline["Offline Training (CPU)"]
        Raw["NASA C-MAPSS FD001 (Simulated)"] --> Cap["RUL cap = 125"]
        Cap --> Split["Engine-wise Split (80/20)"]
        Split --> Eval["v1 baseline/RF/XGB -> v2 roll5 + step_3x weighting"]
        Eval --> Art["models/v2/model.json + metadata.json"]
    end

    Art -->|"Baked into slim image"| API
    API --> Predict["/predict (xgboost-cpu + pred_contribs)"]
    API --> History["/history (paginated)"]
    API --> Health["/health (no auth, no Gemini)"]
    API --> Ask["/ask (grounded RAG)"]

    Predict --> DB["Neon Postgres + pgvector"]
    History --> DB
    Ask --> DB
    Ask --> Gemini["Gemini API (gemini-embedding-001 + gemini-3.5-flash-lite)"]
    Secrets["GCP Secret Manager"] -.->|"Injected at runtime"| API
    GH["GitHub Actions (WIF, no key files)"] -->|"pytest -> slim Docker -> cleanup policy -> deploy"| AR["Artifact Registry"]
    AR --> API
```

---

## Real Measured Metrics (Simulated FD001)

Data checksums and source URLs are recorded in [data/DATA_MANIFEST.md](data/DATA_MANIFEST.md).

> **Important evaluation transparency note:** All `v2` modeling choices — causal 5-cycle rolling features, `step_3x` low-RUL sample weights, and the separate critical alert threshold (`<= 25` cycles) — were evaluated and selected **strictly on the 80/20 engine-wise validation split** (`train_FD001`, 0 overlap). However, because `test_FD001` results were **already viewed during `v1`**, the `v2` test numbers below are **NOT a blind holdout** and are reported transparently for comparison.

### Before (`v1`) vs After (`v2`) Comparison
True critical definition remains **`true_rul <= 20` cycles** throughout.

| Metric | Mean Baseline | `v1` (single-cycle, unweighted, alert `<= 20`) | `v2` (`roll5_step3x`, alert `<= 20`) | **`v2` (`roll5_step3x`, alert `<= 25`)** |
| :--- | ---: | ---: | ---: | ---: |
| Val RMSE / MAE | `41.7208` / `36.9298` | `16.7852` / `12.0821` | `16.5409` / `11.7410` | `16.5409` / `11.7410` |
| Val Critical Recall | — | `0.8167` | `0.8405` | **`0.9548`** |
| Val Critical Precision | — | `0.9295` | `0.9314` | `0.8150` |
| Val Critical F1 | — | `0.8695` | `0.8836` | `0.8794` |
| Test RMSE / MAE (raw `RUL_FD001`) | `43.0670` / `35.9000` | **`17.8461` / `13.0536`** | `18.3441` / `13.2551` | `18.3441` / `13.2551` |
| Test RMSE / MAE (capped@125) | `41.9418` / `34.8300` | **`16.8520` / `11.9836`** | `17.3411` / `12.1851` | `17.3411` / `12.1851` |
| **Test Critical Recall** | — | `0.6250` (10/16) | `0.8750` (14/16) | **`0.9375` (15/16)** |
| Test Critical Precision | — | `0.9091` | `0.9333` | `0.8333` |
| Test Critical F1 | — | `0.7407` | `0.9032` | `0.8823` |
| Missed Critical Test Engines | — | 6 (`20, 24, 31, 36, 41, 92`) | 2 | **1 (`41`: true 18, pred 52.67)** |
| False Alarm Test Engines | — | 1 (`49`) | 1 | 3 (`49`, `90`, `91`) |
| Model Artifact Size | — | `1,051.05 KB` (17 feats) | `1,089.83 KB` (47 feats) | `1,089.83 KB` (47 feats) |

*Trade-off:* `step_3x` weighting (`3.0` if `rul <= 30`, `1.5` if `30 < rul <= 60`, else `1.0`) intentionally trades slightly higher overall RMSE (`17.85` -> `18.34`, still far below baseline `43.07`) to focus accuracy near failure.

### Validation-ONLY Experiments (`models/val_experiments_v2.json`, NO test data used)
| Experiment | Val RMSE | Val MAE | R@20 | P@20 | R@25 | P@25 | R@28 | P@28 | R@30 | P@30 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1_single_unweighted` | 16.7852 | 12.0821 | 0.817 | 0.929 | 0.917 | 0.817 | 0.948 | 0.764 | 0.960 | 0.718 |
| `single_step3x` | 17.0967 | 12.3167 | 0.831 | 0.906 | 0.938 | 0.782 | 0.960 | 0.713 | 0.974 | 0.659 |
| `single_expsmooth` | 17.0424 | 12.3779 | 0.824 | 0.915 | 0.929 | 0.791 | 0.960 | 0.730 | 0.974 | 0.687 |
| `roll5_unweighted` | **16.2771** | **11.5051** | 0.833 | 0.926 | 0.921 | 0.843 | 0.957 | 0.772 | 0.976 | 0.726 |
| **`roll5_step3x` (selected)** | 16.5409 | 11.7410 | 0.841 | 0.931 | **0.955** | **0.815** | 0.979 | 0.727 | 0.983 | 0.670 |
| `roll10_unweighted` | 16.2910 | 11.6633 | 0.812 | 0.934 | 0.912 | 0.842 | 0.943 | 0.756 | 0.967 | 0.716 |
| `roll10_step3x` | 16.4232 | 11.8240 | 0.855 | 0.916 | 0.941 | 0.811 | 0.967 | 0.732 | 0.976 | 0.671 |
| `roll10_expsmooth` | 16.4630 | 11.9143 | 0.852 | 0.923 | 0.929 | 0.821 | 0.964 | 0.735 | 0.969 | 0.695 |

### `v2` Validation Recall vs Precision Trade-off (`roll5_step3x`)
| Alert Threshold (`predicted_rul <= T`) | Recall | Precision | F1 |
| ---: | ---: | ---: | ---: |
| `20` | 0.8405 | 0.9314 | 0.8836 |
| `22` | 0.8929 | 0.8907 | 0.8918 |
| **`25` (chosen on val)** | **0.9548** | **0.8150** | **0.8794** |
| `28` | 0.9786 | 0.7265 | 0.8339 |
| `30` | 0.9833 | 0.6699 | 0.7969 |
| `32` | 0.9881 | 0.6194 | 0.7615 |
| `35` | 0.9952 | 0.5486 | 0.7073 |

### Health Status Thresholds (`v2`)
- **True critical definition:** `true_rul <= 20` cycles
- **Alert threshold (`critical`):** `predicted_rul <= 25` cycles *(5-cycle safety buffer)*
- **`warning`:** `25 < predicted_rul <= 50` cycles
- **`healthy`:** `predicted_rul > 50` cycles

### Gemini Configuration (`google-genai` SDK)
- **Embedding model:** `gemini-embedding-001` (`EMBEDDING_DIM=768`, configurable)
- **Chat model:** `gemini-3.5-flash-lite` (`GEMINI_CHAT_MODEL`, configurable)
- **Unsupported parameters removed:** Per official docs, `gemini-3.5-flash-lite` does **not** support `temperature`, `top_p`, `top_k`, or `thinking_budget`. Grounding is steered with `system_instruction` and `thinking_config=types.ThinkingConfig(thinking_level=MINIMAL)` (configurable via `GEMINI_THINKING_LEVEL`).

---

## Honest Limitations
1. **Simulated data only:** FD001 models a single sea-level operating condition and single fault mode (HPC degradation).
2. **`test_FD001` not blind for `v2`:** Already inspected once after `v1`; Engine 41 (`true=18, pred=52.67`) remains a large miss.
3. **Rolling-history cold start on API:** Calling `POST /predict` without `recent_history` (last 4 readings) still works (`min_periods=1`), but returns a `warning` because rolling context is shortened.
4. **Sample RAG corpus:** Maintenance docs are educational samples. Live 20-question RAG evaluation requires your `DATABASE_URL` and `GEMINI_API_KEY`.
5. **Cold starts & in-memory metrics:** Cloud Run `min-instances=0` adds startup latency after idle periods; `/metrics` counters reset per instance, while `daily_usage` quotas persist in Postgres.
6. **Gemini free-tier privacy:** Inputs may be used by Google to improve models — do not send sensitive industrial data.

---

## Local Setup (PowerShell) — Load `.env`, Apply Schema, Ingest & Test

```powershell
# 1. Create venv & install deps (recommended outside OneDrive at C:\projects\machinecare)
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-train.txt -r requirements-dev.txt

# 2. Run all unit & mocked tests
.venv\Scripts\python.exe -m pytest -v

# 3. Create .env from .env.example (NEVER commit .env!), fill real values, then load into THIS PowerShell session:
Get-Content .env | ForEach-Object {
    $line = $_.Trim()
    if ($line -and -not $line.StartsWith('#')) {
        $name, $value = $line -split '=', 2
        [System.Environment]::SetEnvironmentVariable($name.Trim(), $value.Trim(), 'Process')
    }
}

# 4. Apply repeatable Neon Postgres + pgvector schema (safe to re-run):
.venv\Scripts\python.exe -c "from src.api.config import get_settings; from src.api.db import Database; Database(get_settings()).init_schema(); print('Schema applied OK')"

# 5. Ingest SAMPLE docs into pgvector & run live 20-question RAG eval:
.venv\Scripts\python.exe -m src.rag.ingest --docs-dir data/docs
.venv\Scripts\python.exe -m src.rag.eval_rag --questions tests/rag_eval_20.json --delay 2.0

# 6. Run locally:
.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload
.venv\Scripts\python.exe -m streamlit run src/dashboard/app.py
```

---

## Deployment via Google Cloud Shell (No local `gcloud` needed)

> **Cost warning:** Enabling Cloud Run, Artifact Registry, and Secret Manager requires attaching a **billing account** to your GCP project. Stay inside free tiers with `min-instances=0`, `max-instances=1`, 512 MiB memory, 3 secrets, and the cleanup policy below. Create a **\$1 Budget Alert** first.

Open **Google Cloud Shell** (`https://console.cloud.google.com` → terminal icon `>_` at top right) and run these bash commands:

```bash
# 1. Set your variables (edit these 3 values!)
export PROJECT_ID="your-gcp-project-id"
export GITHUB_REPO="your-github-username/your-repo-name"
export REGION="us-central1"

gcloud config set project "$PROJECT_ID"
export PROJECT_NUM=$(gcloud projects describe "$PROJECT_ID" --format="value(projectNumber)")

# 2. Enable required APIs
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  iamcredentials.googleapis.com

# 3. Create Artifact Registry repo & upload cleanup policy (keeps latest 2 tagged images)
gcloud artifacts repositories create machinecare \
  --repository-format=docker --location="$REGION"

cat <<'EOF' > ar-cleanup-policy.json
[
  {"name":"delete-untagged-1d","action":{"type":"Delete"},"condition":{"tagState":"UNTAGGED","olderThan":"86400s"}},
  {"name":"keep-latest-2","action":{"type":"Keep"},"mostRecentVersions":{"keepCount":2}}
]
EOF

gcloud artifacts repositories set-cleanup-policies machinecare \
  --location="$REGION" --policy=ar-cleanup-policy.json

# 4. Create Secret Manager secrets (paste value when prompted, then Ctrl+D — never echoed in history)
for SECRET in machinecare-api-key machinecare-database-url machinecare-gemini-api-key; do
  gcloud secrets create "$SECRET" --replication-policy=automatic
  echo "Paste value for $SECRET, press Enter, then Ctrl+D:"
  gcloud secrets versions add "$SECRET" --data-file=-
done

# 5. Create deployer Service Account (least privilege, NO JSON key file)
gcloud iam service-accounts create github-deployer
export SA="github-deployer@${PROJECT_ID}.iam.gserviceaccount.com"
for ROLE in roles/artifactregistry.writer roles/run.admin roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${SA}" --role="$ROLE"
done

# 6. Allow Cloud Run runtime SA to read the 3 secrets
for SECRET in machinecare-api-key machinecare-database-url machinecare-gemini-api-key; do
  gcloud secrets add-iam-policy-binding "$SECRET" \
    --member="serviceAccount:${PROJECT_NUM}-compute@developer.gserviceaccount.com" \
    --role="roles/secretmanager.secretAccessor"
done

# 7. Workload Identity Federation restricted strictly to YOUR GitHub repository
gcloud iam workload-identity-pools create github-pool --location=global
gcloud iam workload-identity-pools providers create-oidc github-provider \
  --location=global \
  --workload-identity-pool=github-pool \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository == '${GITHUB_REPO}'"

gcloud iam service-accounts add-iam-policy-binding "$SA" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUM}/locations/global/workloadIdentityPools/github-pool/attribute.repository/${GITHUB_REPO}"

# 8. Print exact values to paste into GitHub Repository Variables
echo "GCP_PROJECT_ID=$PROJECT_ID"
echo "GCP_REGION=$REGION"
echo "AR_REPO=machinecare"
echo "CLOUD_RUN_SERVICE=machinecare-api"
echo "GCP_WIF_PROVIDER=projects/${PROJECT_NUM}/locations/global/workloadIdentityPools/github-pool/providers/github-provider"
echo "GCP_DEPLOYER_SA=$SA"
```

Add those values (+ `STREAMLIT_APP_ORIGIN` and `DEPLOY_ENABLED=true`) under **GitHub → Settings → Secrets and variables → Actions → Variables** (none are secrets!). Push to `main` to run `pytest`, build the slim Docker image, and deploy to Cloud Run!

Finally, deploy the dashboard on **Streamlit Community Cloud** (`https://share.streamlit.io`, main file `src/dashboard/app.py`) with `API_BASE_URL` and `API_KEY` inside **App Settings → Secrets**.
