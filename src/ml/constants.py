"""Shared constants for MachineCare ML pipeline and API.

Dataset notice:
NASA C-MAPSS FD001 is SIMULATED jet engine run-to-failure sensor data.
It is NOT real production airline maintenance data.
"""

from __future__ import annotations

DATASET_NAME = "NASA C-MAPSS FD001"
DATASET_LABEL = "Simulated jet engine data (NASA C-MAPSS FD001)"

# Piecewise-linear RUL cap used during training.
# Early in an engine's life sensors stay flat/healthy; capping at 125 cycles
# lets the model focus its capacity on the degradation phase.
RUL_CAP = 125

# Column layout of train_FD001.txt and test_FD001.txt (26 whitespace-separated columns)
INDEX_COLS = ["engine_id", "cycle"]
OP_SETTING_COLS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLUMNS = INDEX_COLS + OP_SETTING_COLS + SENSOR_COLS
FEATURE_CANDIDATE_COLS = OP_SETTING_COLS + SENSOR_COLS

# Human-readable names from NASA C-MAPSS documentation (Saxena & Goebel, 2008)
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "op_setting_1": "Operational setting 1 (altitude proxy)",
    "op_setting_2": "Operational setting 2 (Mach number proxy)",
    "op_setting_3": "Operational setting 3 (TRA proxy)",
    "sensor_1": "Total temperature at fan inlet (T2, °R)",
    "sensor_2": "Total temperature at LPC outlet (T24, °R)",
    "sensor_3": "Total temperature at HPC outlet (T30, °R)",
    "sensor_4": "Total temperature at LPT outlet (T50, °R)",
    "sensor_5": "Pressure at fan inlet (P2, psia)",
    "sensor_6": "Total pressure in bypass-duct (P15, psia)",
    "sensor_7": "Total pressure at HPC outlet (P30, psia)",
    "sensor_8": "Physical fan speed (Nf, rpm)",
    "sensor_9": "Physical core speed (Nc, rpm)",
    "sensor_10": "Engine pressure ratio (P50/P2)",
    "sensor_11": "Static pressure at HPC outlet (Ps30, psia)",
    "sensor_12": "Ratio of fuel flow to Ps30 (phi, pps/psi)",
    "sensor_13": "Corrected fan speed (NRf, rpm)",
    "sensor_14": "Corrected core speed (NRc, rpm)",
    "sensor_15": "Bypass ratio (BPR)",
    "sensor_16": "Burner fuel-air ratio (farB)",
    "sensor_17": "Bleed enthalpy (htBleed)",
    "sensor_18": "Demanded fan speed (Nf_dmd, rpm)",
    "sensor_19": "Demanded corrected fan speed (PCNfR_dmd, rpm)",
    "sensor_20": "HPT coolant bleed (W31, lbm/s)",
    "sensor_21": "LPT coolant bleed (W32, lbm/s)",
}

# Heuristic health status thresholds (in predicted remaining cycles)
# Documented clearly as project thresholds for simulated FD001 data — NOT aviation limits.
HEALTH_THRESHOLDS = {
    "critical_max_rul": 20.0,  # <= 20 cycles: immediate attention
    "warning_max_rul": 50.0,   # > 20 and <= 50 cycles: schedule maintenance
    # > 50 cycles: healthy
}


def classify_health_status(
    predicted_rul: float,
    critical_max_rul: float | None = None,
    warning_max_rul: float | None = None,
) -> str:
    """Map a predicted RUL value (cycles) to a health status label.

    Defaults to HEALTH_THRESHOLDS (critical <= 20, warning <= 50) for backward compatibility.
    Models with a separate alert buffer (e.g. v2: alert <= 25) pass critical_max_rul explicitly.
    """
    crit = HEALTH_THRESHOLDS["critical_max_rul"] if critical_max_rul is None else critical_max_rul
    warn = HEALTH_THRESHOLDS["warning_max_rul"] if warning_max_rul is None else warning_max_rul
    if predicted_rul <= crit:
        return "critical"
    if predicted_rul <= warn:
        return "warning"
    return "healthy"
