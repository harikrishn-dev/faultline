# FaultLine — 3-Minute Demo Script

## 1. Local Full-Stack Setup (Windows 11 PowerShell)

```powershell
git clone https://github.com/harikrishn-dev/faultline.git
cd faultline
.\tasks.ps1 setup
.\tasks.ps1 test
```

## 2. Walkthrough (Works in Live Mode or Static GitHub Pages Replay)

1. **Cases Screen**: Open the workbench. Point out that every incident uses an opaque ID (`fl_re2_...`, `fl_re3_...`) — no service name or fault type is visible in the ID or URL.
2. **Investigation Screen**: Click a case to open the timeline.
   - Show the **80% onset uncertainty band** and MAP onset line computed by robust CUSUM (`src/faultline/onset/cusum.py`) without any ground-truth fault time.
   - Inspect the **Cytoscape.js service call graph** (or explicit metric-only fallback notice on Sock Shop).
   - Compare **Ranked Suspects** across `ensemble_marginalised`, `baro_iqr`, `n_sigma`, `alert_count`, and `graph_ppr`.
   - Read the **Deterministic Evidence** cards (pre/post metric medians, spiking log templates, degraded trace edges — zero LLM).
   - Click **Reveal** to expose the hidden ground-truth culprit and true `inject_time` dashed line on the timeline.
   - Click **Download Report (.md)** to export the incident report.
3. **Trust Lab Screen**:
   - Drag the **Alarm Offset Slider** from `-120 s` to `+120 s` and observe whether the top-1 suspect holds steady or flips.
   - Review the **Modality Drop-Out** and **Seeded Noise** tables.
4. **Benchmark Screen**:
   - Switch between **RE2 (Primary)**, **RE3 (Code Faults)**, and **RE1 (Dev)**.
   - Highlight the **Alarm-Offset Accuracy Curve**: when alarms fire 60–120 s late on RE2, `n_sigma` collapses from `0.858` to `0.160` (+60 s) and `0.096` (+120 s), while `baro_iqr` and `ensemble_marginalised` stay at `0.845–0.854` (+60 s).
   - Open a real misranked case from the **Failures Gallery**.
5. **Live Chaos Lab (Local Only, Toy Environment)**:
   - Run `.\tasks.ps1 lab` in one terminal and `.\tasks.ps1 api` in another.
   - Inject a bounded 30-second latency fault into `payments`, then click **Stop All Faults**.
