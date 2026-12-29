# Data Manifest — NASA C-MAPSS FD001

> **Simulated jet engine data (NASA C-MAPSS FD001)** — This dataset is simulated run-to-failure turbofan sensor data, not real airline operational data.

**Original citation:** Saxena, A., & Goebel, K. (2008). Turbofan Engine Degradation Simulation Data Set. NASA Ames Prognostics Data Repository.

**Recorded (UTC):** `2026-12-29T06:17:45.619673+00:00`

| File | Size (bytes) | SHA-256 | Source URL used |
| :--- | ---: | :--- | :--- |
| `train_FD001.txt` | 3,515,356 | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` | https://raw.githubusercontent.com/antoinetordeux/RUL_predict_Turbofan/main/train_FD001.txt |
| `test_FD001.txt` | 2,228,855 | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` | https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/test_FD001.txt |
| `RUL_FD001.txt` | 429 | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` | https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/RUL_FD001.txt |

To re-download all three files from a single mirror:
`python -m src.ml.download_data --out-dir data/raw` (default mirror: `https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData`).
