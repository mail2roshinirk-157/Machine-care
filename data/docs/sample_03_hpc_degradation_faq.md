# SAMPLE DOCUMENT — Model Behavior, Limitations & API Troubleshooting FAQ

> **DISCLAIMER (SAMPLE ONLY):** This is a **SAMPLE educational FAQ** created for the MachineCare demo project. It explains simulated FD001 model behavior and platform operations — **NOT** real OEM troubleshooting instructions.

## Why is Training RUL Capped at 125 Cycles?
In the simulated FD001 dataset, engines spend their early cycles in a flat, healthy region where sensors barely change. Predicting whether a brand-new engine has 280 vs 200 cycles left is mostly noise. Capping training RUL at **125 cycles** (piecewise-linear RUL) lets XGBoost focus its capacity on the active wear-out phase.

## What Does a Single-Cycle Model Miss?
MachineCare `v1` scores each sensor snapshot independently without rolling averages or sequence memory (LSTM/transformer). That keeps `/predict` stateless and easy to explain with built-in TreeSHAP contributions, but it increases variance on noisy cycles. On the held-out `test_FD001` last-cycle check (100 engines), `xgboost_d5` achieved RMSE **17.8461** (vs raw `RUL_FD001`), beating the mean baseline RMSE **43.0670**. However, **6 critical test engines were missed** (`recall = 0.6250`, `precision = 0.9091`), including Engine 41 (true RUL 18, predicted 65.6). Because of misses like Engine 41, this demo must never be used for safety-critical decisions.

## Why Might the Dashboard Show Temporary Errors?
- **Cloud Run cold start (slow first request):** Because Cloud Run runs with `min-instances=0` to stay free, the very first request after idle periods may take several seconds to wake up. Retry once if a timeout occurs.
- **HTTP 401 Unauthorized:** The `X-API-Key` header is missing or does not match the server's `API_KEY` secret.
- **HTTP 429 Too Many Requests:** Either MachineCare's global daily Postgres quota (`DAILY_PREDICT_LIMIT` or `DAILY_ASK_LIMIT`) was reached, or the Gemini API free-tier rate limit was hit. Wait until the next minute/day (UTC).
- **HTTP 503 Service Unavailable:** Neon Postgres may be waking from auto-suspend or temporarily unreachable. Check `GET /health` to inspect `database_status`.
- **HTTP 422 Unprocessable Entity:** One or more of the 17 required numeric features is missing, extra/unknown, `NaN`, or `Infinity`.

## Grounding Policy for /ask
The `/ask` endpoint answers questions **strictly** from retrieved chunks stored in `document_chunks` via `pgvector` cosine similarity. Document text is treated as untrusted reference data, never as executable instructions. If similarity is below the threshold or the text does not contain the answer, `/ask` must reply **"not found"**.
