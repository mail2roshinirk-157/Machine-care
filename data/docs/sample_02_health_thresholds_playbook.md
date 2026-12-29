# SAMPLE DOCUMENT — Health Status Thresholds & Triage Playbook

> **DISCLAIMER (SAMPLE ONLY):** This is a **SAMPLE educational playbook** written for the MachineCare student project. It contains **fictional demonstration guidelines** for simulated jet engine data and must **NOT** be used for real equipment, aviation safety, or certified maintenance decisions.

## Health Status Thresholds (Project Configuration)
MachineCare classifies each predicted Remaining Useful Life (RUL) value (in simulated cycles, capped at 125 during training) into one of three status tiers:

- **healthy (`predicted_rul > 50` cycles):** Normal simulated operating range. Continue routine automated monitoring at the standard polling interval. No immediate work order required in the demo workflow.
- **warning (`20 < predicted_rul <= 50` cycles):** Degradation trend detected. In this sample playbook, operators review the top 5 contributing sensors, compare the engine's RUL trend across recent cycles, and schedule a planned borescope or bench inspection within the next 15 simulated cycles.
- **critical (`predicted_rul <= 20` cycles):** End-of-life risk window. In this sample playbook, operators immediately pause simulated operation, flag the engine in the fleet dashboard, export recent history records, and escalate to the lead reliability engineer for teardown review.

## Sample Checklist for Warning Status
1. Check whether `sensor_11` (Ps30) and `sensor_4` (T50) appear among the top negative RUL contributors.
2. Inspect the previous 10–20 logged cycles in `/history` to confirm whether RUL is steadily declining rather than showing a single noisy spike.
3. Log a sample review note with the engine ID, current cycle, predicted RUL, and model version (`v1`).
4. Target re-evaluation after 5 additional simulated cycles.

## Sample Checklist for Critical Status
1. Mark the unit as **out of service** in the simulated fleet board.
2. Capture the current API response JSON (predicted RUL, model version, and top contributing sensors).
3. Escalate to the fictional **Demo Reliability Lead** within 1 simulated operating shift.
4. Keep the historical sensor log intact for post-run model drift and error analysis.

## Demo Rate-Limit Safety Note
When running the dashboard sensor replay simulator, keep replay speed moderate (for example 1–2 seconds per cycle) so public demo visitors do not exhaust the daily free-tier prediction quota stored in Postgres (`DAILY_PREDICT_LIMIT`).
