# SAMPLE DOCUMENT — Sensor Glossary for NASA C-MAPSS FD001

> **DISCLAIMER (SAMPLE ONLY):** This is a **SAMPLE educational document** created for the MachineCare demo project. It describes the **simulated** NASA C-MAPSS FD001 turbofan dataset and is **NOT** a real aircraft engine manual or certified maintenance procedure.

## Overview of Simulated Engine Signals
Each row in C-MAPSS FD001 represents one simulated operating cycle of a turbofan engine under a single sea-level operating condition and a single fault mode: gradual High-Pressure Compressor (HPC) degradation.

MachineCare's `v1` model uses **17 non-constant features** (2 operational settings and 15 sensors). Seven columns stayed constant on the training split and were dropped: `op_setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, and `sensor_19`.

## High-Impact Sensors (Top SHAP Drivers in Model v1)
- **sensor_11 (Ps30, psia):** Static pressure at the High-Pressure Compressor (HPC) outlet. This is the single strongest predictor in MachineCare `v1` (`mean |SHAP| = 9.3022`). As simulated HPC degradation progresses, pressure stability trends downward.
- **sensor_9 (Nc, rpm):** Physical core speed. Second strongest driver (`mean |SHAP| = 7.1303`). Rising core speed shifts can indicate the engine is working harder to maintain thrust.
- **sensor_4 (T50, °R):** Total temperature at the Low-Pressure Turbine (LPT) outlet. Third strongest driver (`mean |SHAP| = 4.8442`). Elevated LPT outlet temperatures often accompany reduced component efficiency.
- **sensor_12 (phi, pps/psi):** Ratio of fuel flow to Ps30 static pressure (`mean |SHAP| = 4.4988`).
- **sensor_14 (NRc, rpm):** Corrected core speed (`mean |SHAP| = 4.2180`).

## Other Active Sensors Used by Model v1
- **sensor_2 (T24, °R):** Total temperature at Low-Pressure Compressor (LPC) outlet.
- **sensor_3 (T30, °R):** Total temperature at HPC outlet.
- **sensor_6 (P15, psia):** Total pressure in the bypass duct.
- **sensor_7 (P30, psia):** Total pressure at HPC outlet.
- **sensor_8 (Nf, rpm):** Physical fan speed.
- **sensor_13 (NRf, rpm):** Corrected fan speed.
- **sensor_15 (BPR):** Bypass ratio.
- **sensor_17 (htBleed):** Bleed enthalpy.
- **sensor_20 (W31, lbm/s):** HPT coolant bleed flow proxy.
- **sensor_21 (W32, lbm/s):** LPT coolant bleed flow proxy.

## Operational Settings
- **op_setting_1:** Altitude proxy (single operating condition in FD001, small numerical jitter).
- **op_setting_2:** Mach number proxy (near zero in FD001).
- **op_setting_3:** Throttle resolver angle proxy (constant in FD001, dropped during training).
