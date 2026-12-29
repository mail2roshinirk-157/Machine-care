"""Feature drift check comparing recent sensor readings against train_FD001 reference stats.

Computes Population Stability / standardized mean shift (z-shift) per sensor using
stats saved in models/v1/metadata.json.

Usage:
    python -m src.ml.drift --input data/sample/test_fd001_replay_sample.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def compute_drift_report(
    incoming_df: pd.DataFrame,
    metadata_path: Path = Path("models/v1/metadata.json"),
    warn_z: float = 0.5,
    alert_z: float = 1.0,
) -> dict[str, Any]:
    """Compare incoming feature mean & spread against full training reference stats."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    ref_stats: dict[str, dict[str, float]] = metadata["feature_stats_train_full"]

    features_report: list[dict[str, Any]] = []
    alerts = 0
    warnings = 0

    for feat, ref in ref_stats.items():
        if feat not in incoming_df.columns:
            continue
        series = pd.to_numeric(incoming_df[feat], errors="coerce").dropna()
        if series.empty:
            continue
        ref_mean = float(ref["mean"])
        ref_std = max(float(ref["std"]), 1e-9)
        cur_mean = float(series.mean())
        cur_std = float(series.std(ddof=0))
        z_shift = abs(cur_mean - ref_mean) / ref_std
        out_of_range_frac = float(
            ((series < float(ref["min"])) | (series > float(ref["max"]))).mean()
        )

        if z_shift >= alert_z:
            status = "drift_alert"
            alerts += 1
        elif z_shift >= warn_z:
            status = "drift_warning"
            warnings += 1
        else:
            status = "ok"

        features_report.append(
            {
                "feature": feat,
                "train_mean": round(ref_mean, 4),
                "incoming_mean": round(cur_mean, 4),
                "train_std": round(ref_std, 4),
                "incoming_std": round(cur_std, 4),
                "abs_z_shift": round(z_shift, 4),
                "out_of_train_range_pct": round(out_of_range_frac * 100.0, 2),
                "status": status,
            }
        )

    features_report.sort(key=lambda r: r["abs_z_shift"], reverse=True)
    overall = "drift_alert" if alerts > 0 else ("drift_warning" if warnings > 0 else "ok")
    return {
        "model_version": metadata["model_version"],
        "rows_checked": int(len(incoming_df)),
        "thresholds": {"warn_abs_z": warn_z, "alert_abs_z": alert_z},
        "overall_status": overall,
        "alert_count": alerts,
        "warning_count": warnings,
        "features": features_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check sensor feature drift vs FD001 training data.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with sensor columns")
    parser.add_argument("--metadata", type=Path, default=Path("models/v1/metadata.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    report = compute_drift_report(df, args.metadata)
    print(
        f"Drift check ({report['rows_checked']} rows): overall={report['overall_status']} "
        f"(alerts={report['alert_count']}, warnings={report['warning_count']})"
    )
    for row in report["features"][:5]:
        print(
            f"  {row['feature']:<12} | z_shift={row['abs_z_shift']:.4f} | "
            f"out_of_range={row['out_of_train_range_pct']:.2f}% | {row['status']}"
        )


if __name__ == "__main__":
    main()
