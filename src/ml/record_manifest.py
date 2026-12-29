"""Record public data sources and SHA-256 checksums for reproducibility."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.ml.constants import DATASET_LABEL, DATASET_NAME

DATA_SOURCES = {
    "train_FD001.txt": "https://raw.githubusercontent.com/antoinetordeux/RUL_predict_Turbofan/main/train_FD001.txt",
    "test_FD001.txt": "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/test_FD001.txt",
    "RUL_FD001.txt": "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/RUL_FD001.txt",
}
CANONICAL_MIRROR = (
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(raw_dir: Path = Path("data/raw"), out_dir: Path = Path("data")) -> dict:
    files: list[dict] = []
    for name, url in DATA_SOURCES.items():
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing raw data file: {path}")
        files.append(
            {
                "filename": name,
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
                "source_url_used": url,
                "canonical_mirror_url": f"{CANONICAL_MIRROR}/{name}",
            }
        )

    manifest = {
        "dataset": DATASET_NAME,
        "label": DATASET_LABEL,
        "original_reference": (
            "Saxena, A., & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. "
            "NASA Ames Prognostics Data Repository."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "DATA_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    lines = [
        "# Data Manifest — NASA C-MAPSS FD001",
        "",
        f"> **{DATASET_LABEL}** — This dataset is simulated run-to-failure turbofan sensor data, "
        "not real airline operational data.",
        "",
        f"**Original citation:** {manifest['original_reference']}",
        "",
        f"**Recorded (UTC):** `{manifest['generated_at_utc']}`",
        "",
        "| File | Size (bytes) | SHA-256 | Source URL used |",
        "| :--- | ---: | :--- | :--- |",
    ]
    for item in files:
        lines.append(
            f"| `{item['filename']}` | {item['size_bytes']:,} | `{item['sha256']}` | {item['source_url_used']} |"
        )
    lines.extend(
        [
            "",
            "To re-download all three files from a single mirror:",
            f"`python -m src.ml.download_data --out-dir data/raw` (default mirror: `{CANONICAL_MIRROR}`).",
            "",
        ]
    )
    (out_dir / "DATA_MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_manifest()
    print(f"Wrote data/DATA_MANIFEST.json and data/DATA_MANIFEST.md for {len(m['files'])} files.")
    for f in m["files"]:
        print(f"  {f['filename']:<16} {f['size_bytes']:>10,} B  sha256={f['sha256']}")
