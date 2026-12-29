"""Download public NASA C-MAPSS FD001 files into data/raw/.

Dataset notice:
NASA C-MAPSS FD001 is SIMULATED jet engine run-to-failure sensor data.
Usage:
    python -m src.ml.download_data --out-dir data/raw
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE_URLS = [
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData",
    "https://raw.githubusercontent.com/antoinetordeux/RUL_predict_Turbofan/main",
]

REQUIRED_FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]


def download_fd001(out_dir: Path) -> None:
    """Download train_FD001.txt, test_FD001.txt, and RUL_FD001.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_FILES:
        dest = out_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already exists: {dest} ({dest.stat().st_size:,} bytes)")
            continue

        last_err: Exception | None = None
        for base in BASE_URLS:
            url = f"{base}/{filename}"
            try:
                print(f"Downloading {url} ...")
                req = urllib.request.Request(url, headers={"User-Agent": "MachineCare/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                if not data:
                    raise ValueError(f"Empty response from {url}")
                dest.write_bytes(data)
                print(f"Saved {dest} ({len(data):,} bytes)")
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"Failed from {base}: {exc}")

        if last_err is not None:
            raise RuntimeError(
                f"Could not download {filename} from any public mirror. Last error: {last_err}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NASA C-MAPSS FD001 dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    download_fd001(args.out_dir)


if __name__ == "__main__":
    main()
