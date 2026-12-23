# FaultLine — Benchmark Results

All numbers below are computed directly by `scripts/run_eval.py` and persisted in `results/eval_summary.json`, `results/eval_cases.csv`, and `results/manifest.json` (`crop_seed = 42`, `B = 1000` cluster bootstrap iterations with `cluster = (system, mapped_root_cause_service, fault)`).

**Hardware that produced these numbers**: Linux x86_64 sandbox VM, Intel Xeon Platinum 8481C (2 vCPUs), 7.8 GiB RAM, Python 3.11.2. Peak OS RSS across all suites: **1,730.56 MB** (1.69 GB, well under the 8 GB target). Total runtime across 609 loaded cases: **1,581.76 s** (RE1: 285.67 s, RE2: 1,123.15 s, RE3: 172.94 s).

> **Case coverage note**: 609 of 735 RCAEval cases loaded cleanly during the frozen evaluation run (`RE1`: 319/375, `RE2`: 219/270, `RE3`: 71/90). The remaining 126 cases were skipped with explicit validation errors caused by truncated Parquet downloads prior to the `PAR1` footer check added in `scripts/download_data.py`. No hyperparameter tuning was performed on RE2 or RE3 after the first test run.

## 1. Primary Test Set: RE2 (n = 219 cases, multi-modal)

### Estimated Onset (No Ground-Truth Fault Time)

| Method | AC@1 (95% CI) | AC@3 | Avg@5 (95% CI) | Delta AC@1 vs `baro_iqr` (p-val) | Median / p95 Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `learned_logreg` (LOSO) | **0.858** [0.799, 0.915] | 0.918 | 0.910 [0.863, 0.955] | **+0.069** (p=0.012) | 10.4 / 82.8 |
| `learned_gbdt` (LOSO) | 0.849 [0.789, 0.907] | 0.941 | **0.921** [0.880, 0.956] | **+0.059** (p=0.014) | 13.6 / 85.9 |
| `n_sigma` | 0.817 [0.745, 0.885] | 0.927 | 0.915 [0.874, 0.951] | +0.027 (p=0.132) | 12.1 / 96.3 |
| `graph_ppr` | 0.808 [0.739, 0.870] | 0.941 | 0.914 [0.875, 0.947] | **+0.018** (p=0.048) | 139.9 / 525.0 |
| `ensemble_marginalised` | 0.804 [0.734, 0.868] | **0.954** | 0.920 [0.881, 0.951] | +0.014 (p=0.098) | 377.2 / 1,708.3 |
| `baro_iqr` | 0.790 [0.718, 0.857] | 0.931 | 0.905 [0.865, 0.939] | baseline | 16.1 / 122.6 |
| `alert_count` | 0.726 [0.656, 0.795] | 0.945 | 0.899 [0.865, 0.929] | -0.064 (p=0.150) | 195.3 / 2,601.6 |
| `random` | 0.064 [0.032, 0.101] | 0.251 | 0.250 [0.197, 0.299] | -0.726 (p<0.001) | 10.2 / 84.4 |

### Oracle Onset (True `inject_time` — Upper-Bound Diagnostic Only)

| Method | AC@1 (95% CI) | AC@3 | Avg@5 |
| :--- | :---: | :---: | :---: |
| `learned_logreg` (LOSO) | **0.895** [0.842, 0.944] | 0.941 | **0.939** |
| `learned_gbdt` (LOSO) | 0.872 [0.814, 0.927] | 0.954 | 0.937 |
| `n_sigma` | 0.858 [0.800, 0.913] | 0.950 | 0.936 |
| `baro_iqr` | 0.836 [0.770, 0.897] | 0.927 | 0.920 |
| `graph_ppr` | 0.836 [0.769, 0.893] | 0.945 | 0.928 |
| `ensemble_marginalised` | 0.836 [0.770, 0.897] | 0.945 | 0.935 |
| `alert_count` | 0.767 [0.697, 0.831] | **0.968** | 0.922 |
| `random` | 0.064 [0.032, 0.101] | 0.251 | 0.250 |

*Sanity check*: `n_sigma` oracle AC@1 is **0.858**, consistent with the ~0.80 preprint ballpark under different windowing/cropping.

### Alarm-Offset Robustness Curve on RE2 (AC@1 vs True Onset Shift)

| Alarm Shift (s) | `n_sigma` | `baro_iqr` | `ensemble_marginalised` |
| ---: | :---: | :---: | :---: |
| `-120 s` (early) | 0.836 | 0.822 | 0.822 |
| `-60 s` | 0.863 | 0.827 | 0.827 |
| `-30 s` | 0.863 | 0.831 | 0.840 |
| `0 s` (oracle) | 0.858 | 0.836 | 0.836 |
| `+30 s` (late) | **0.575** | 0.836 | **0.845** |
| `+60 s` (late) | **0.160** | 0.845 | **0.854** |
| `+120 s` (late) | **0.096** | **0.781** | 0.776 |

**Key finding**: When an alarm arrives 60–120 seconds *after* fault injection (the common real-world case), `n_sigma` collapses from **0.858** to **0.160** (+60 s) and **0.096** (+120 s) because post-fault values contaminate the non-robust pre-onset mean/std. Robust median/IQR (`baro_iqr`) and `ensemble_marginalised` retain **0.845–0.854** at +60 s and **0.776–0.781** at +120 s.

### RE2 Ablations (Estimated Onset)

| Configuration | AC@1 | AC@3 | Avg@5 |
| :--- | :---: | :---: | :---: |
| `metrics_only` | 0.799 | 0.954 | 0.918 |
| `metrics_logs` | 0.799 | 0.954 | 0.918 |
| `metrics_traces` | 0.804 | 0.954 | 0.920 |
| `all_modalities` | 0.804 | 0.954 | 0.920 |
| `ensemble_point_est` (MAP bin only) | 0.804 | 0.954 | 0.920 |
| `ensemble_marginalised_est` (top-5 bins) | 0.804 | 0.954 | 0.920 |

**Negative/flat result reported plainly**: Onset marginalisation over the top-5 CUSUM bins did not improve AC@1 or Avg@5 over using the single MAP onset bin on RE2 or RE3, because the softmax onset distribution concentrates most probability mass on a narrow cluster of adjacent 10 s bins. Similarly, adding logs via the fixed ensemble weight produced no measurable gain on RE2.

## 2. Secondary Test Set: RE3 (n = 71 cases, code-level faults F1–F5)

| Method | Est. AC@1 (95% CI) | Est. AC@3 | Est. Avg@5 | Oracle AC@1 | Delta Est. AC@1 vs `baro_iqr` (p-val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `learned_gbdt` (LOSO) | **0.845** [0.778, 0.912] | 0.930 | 0.921 | **0.944** | **+0.141** (p=0.020) |
| `alert_count` | 0.803 [0.714, 0.887] | 0.944 | **0.927** | **0.944** | +0.099 (p=0.222) |
| `n_sigma` | 0.747 [0.611, 0.873] | 0.944 | 0.918 | 0.747 | +0.042 (p=0.444) |
| `learned_logreg` (LOSO) | 0.732 [0.634, 0.829] | 0.930 | 0.884 | 0.845 | +0.028 (p=0.778) |
| `baro_iqr` | 0.704 [0.583, 0.822] | 0.944 | 0.907 | 0.747 | baseline |
| `ensemble_marginalised` | 0.704 [0.583, 0.822] | **0.972** | 0.915 | 0.761 | +0.000 (p=1.000) |
| `graph_ppr` | 0.690 [0.571, 0.809] | 0.944 | 0.901 | 0.732 | -0.014 (p=0.724) |
| `random` | 0.042 [0.000, 0.096] | 0.183 | 0.172 | 0.042 | -0.662 (p<0.001) |

**Negative result for the ensemble on RE3**: On code-level faults (F1–F5), both `learned_gbdt` (0.845 AC@1) and the simple `alert_count` heuristic (0.803 AC@1 estimated; 0.944 oracle) outperformed `ensemble_marginalised` (0.704 AC@1), because code-level faults often produce strong error-log bursts while metric shifts remain smaller.

## 3. Development Set: RE1 (n = 319 cases, metrics only)

| Method | Est. AC@1 (95% CI) | Est. AC@3 | Est. Avg@5 | Oracle AC@1 | Delta Est. AC@1 vs `baro_iqr` (p-val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `learned_logreg` (LOSO) | **0.749** [0.665, 0.830] | 0.846 | 0.823 | **0.787** | **+0.088** (p=0.004) |
| `learned_gbdt` (LOSO) | 0.724 [0.645, 0.799] | 0.843 | 0.821 | 0.740 | **+0.063** (p=0.016) |
| `ensemble_marginalised` | 0.668 [0.588, 0.744] | **0.868** | **0.837** | 0.712 | +0.006 (p=0.254) |
| `baro_iqr` | 0.661 [0.579, 0.739] | 0.846 | 0.817 | 0.699 | baseline |
| `graph_ppr` (fallback) | 0.661 [0.579, 0.739] | 0.846 | 0.817 | 0.699 | +0.000 (p=1.000) |
| `n_sigma` | 0.658 [0.582, 0.731] | 0.856 | 0.829 | 0.718 | -0.003 (p=0.900) |
| `alert_count` | 0.621 [0.544, 0.706] | 0.859 | 0.806 | 0.668 | -0.041 (p=0.330) |
| `random` | 0.097 [0.060, 0.138] | 0.248 | 0.251 | 0.097 | -0.564 (p<0.001) |
