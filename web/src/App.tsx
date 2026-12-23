import type * as echarts from "echarts";
import { useEffect, useMemo, useState } from "react";
import {
  DemoBundle,
  DemoCase,
  getLabIncidents,
  injectLabFault,
  loadWorkbenchData,
  stopAllLabFaults,
} from "./api/client";
import { EChartBox } from "./components/EChartBox";
import { ServiceGraph } from "./components/ServiceGraph";

type TabId = "cases" | "investigation" | "trust" | "benchmark" | "lab" | "about";

const METHODS = [
  "ensemble_marginalised",
  "baro_iqr",
  "n_sigma",
  "alert_count",
  "graph_ppr",
] as const;

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [tab, setTab] = useState<TabId>("cases");
  const [bundle, setBundle] = useState<DemoBundle | null>(null);
  const [liveApi, setLiveApi] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const [selectedCaseId, setSelectedCaseId] = useState<string>("");
  const [method, setMethod] = useState<string>("ensemble_marginalised");
  const [revealedIds, setRevealedIds] = useState<Record<string, boolean>>({});
  const [alarmOffset, setAlarmOffset] = useState<number>(0);
  const [benchSuite, setBenchSuite] = useState<"RE2" | "RE3" | "RE1">("RE2");
  const [suiteFilter, setSuiteFilter] = useState<string>("ALL");

  // Toy Live Lab state
  const [labService, setLabService] = useState("payments");
  const [labFaultType, setLabFaultType] = useState("latency");
  const [labIntensity, setLabIntensity] = useState(2);
  const [labDuration, setLabDuration] = useState(30);
  const [labStatus, setLabStatus] = useState<string>("");
  const [labActive, setLabActive] = useState<any[]>([]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    loadWorkbenchData()
      .then(({ bundle: b, liveApiAvailable }) => {
        setBundle(b);
        setLiveApi(liveApiAvailable);
        if (b.cases.length > 0) {
          setSelectedCaseId(b.cases[0].opaque_id);
        }
        setLoading(false);
      })
      .catch((e) => {
        setError(String(e));
        setLoading(false);
      });
  }, []);

  const currentCase: DemoCase | undefined = useMemo(
    () => bundle?.cases.find((c) => c.opaque_id === selectedCaseId) ?? bundle?.cases[0],
    [bundle, selectedCaseId]
  );

  const isRevealed = currentCase ? Boolean(revealedIds[currentCase.opaque_id]) : false;

  const currentRanking = currentCase?.rankings[method] ?? currentCase?.rankings["ensemble_marginalised"];

  const timelineOption = useMemo<echarts.EChartsOption>(() => {
    if (!currentCase) return {};
    const { times_rel_s, service_anomaly_series, onset } = currentCase.timeline;
    const markLines: any[] = [
      {
        xAxis: onset.map_rel_s,
        name: "Est. Onset",
        lineStyle: { color: "#2563eb", width: 2, type: "solid" },
        label: { formatter: `Est. Onset (+${onset.map_rel_s}s)` },
      },
    ];
    if (isRevealed) {
      markLines.push({
        xAxis: currentCase.ground_truth.inject_offset_s,
        name: "True Onset",
        lineStyle: { color: "#dc2626", width: 2, type: "dashed" },
        label: { formatter: `True (+${currentCase.ground_truth.inject_offset_s}s)` },
      });
    }
    const entries = Object.entries(service_anomaly_series);
    return {
      tooltip: { trigger: "axis" as const },
      legend: { type: "scroll" as const, bottom: 0 },
      grid: { top: 28, left: 46, right: 18, bottom: 48 },
      xAxis: { type: "category" as const, data: times_rel_s, name: "s" },
      yAxis: { type: "value" as const, name: "Max |z|" },
      series: entries.map(([svc, vals], idx) => ({
        name: svc,
        type: "line" as const,
        showSymbol: false,
        data: vals,
        lineStyle: { width: idx === 0 ? 2 : 1.3 },
        markArea:
          idx === 0
            ? {
                itemStyle: { color: "rgba(37, 99, 235, 0.14)" },
                data: [[{ xAxis: onset.ci_low_rel_s }, { xAxis: onset.ci_high_rel_s }]],
              }
            : undefined,
        markLine: idx === 0 ? { symbol: "none", data: markLines } : undefined,
      })),
    };
  }, [currentCase, isRevealed]);

  const trustCurveOption = useMemo<echarts.EChartsOption>(() => {
    if (!currentCase) return {};
    const sweep = currentCase.trust.offset_sweep;
    return {
      tooltip: { trigger: "axis" as const },
      grid: { top: 24, left: 52, right: 20, bottom: 38 },
      xAxis: {
        type: "category" as const,
        data: sweep.map((p) => `${p.offset_s >= 0 ? "+" : ""}${p.offset_s}s`),
        name: "Alarm Offset",
      },
      yAxis: { type: "value" as const, min: -0.2, max: 1.05, name: "Spearman Corr" },
      series: [
        {
          name: "Rank Stability",
          type: "line" as const,
          data: sweep.map((p) => p.rank_correlation),
          smooth: false,
          lineStyle: { color: "#2563eb", width: 2.5 },
          itemStyle: { color: "#2563eb" },
        },
      ],
    };
  }, [currentCase]);

  const benchOffsetOption = useMemo<echarts.EChartsOption>(() => {
    const s = bundle?.evaluation_summary?.suites?.[benchSuite];
    if (!s?.offset_curve) return {};
    const shifts = ["-120", "-60", "-30", "0", "30", "60", "120"];
    const methodsToPlot = [
      { key: "ensemble_marginalised", label: "Ensemble", color: "#2563eb" },
      { key: "baro_iqr", label: "BARO-IQR", color: "#0f766e" },
      { key: "n_sigma", label: "N-Sigma", color: "#dc2626" },
    ];
    return {
      tooltip: { trigger: "axis" as const },
      legend: { bottom: 0 },
      grid: { top: 24, left: 48, right: 20, bottom: 44 },
      xAxis: { type: "category" as const, data: shifts.map((x) => `${Number(x) >= 0 ? "+" : ""}${x}s`) },
      yAxis: { type: "value" as const, min: 0, max: 1, name: "AC@1" },
      series: methodsToPlot.map((m) => ({
        name: m.label,
        type: "line" as const,
        data: shifts.map((sh) => s.offset_curve[m.key]?.[sh]?.ac1?.mean ?? null),
        lineStyle: { color: m.color, width: 2.5 },
        itemStyle: { color: m.color },
      })),
    };
  }, [bundle, benchSuite]);

  const downloadReport = () => {
    if (!currentCase) return;
    const blob = new Blob([currentCase.report_md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${currentCase.opaque_id}_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleInjectFault = async () => {
    if (!liveApi) {
      setLabStatus("Static replay mode: start the local API and lab/run_lab.py to inject live faults.");
      return;
    }
    try {
      const res = await injectLabFault({
        service: labService,
        fault_type: labFaultType,
        intensity: labIntensity,
        duration_s: labDuration,
      });
      setLabStatus(`Injected ${labFaultType} on ${labService} (${labDuration}s). Forwarded=${String(res.forwarded_to_lab)}`);
      const inc = await getLabIncidents();
      setLabActive(inc.active_faults ?? []);
    } catch (e) {
      setLabStatus(`Error: ${String(e)}`);
    }
  };

  const handleStopAll = async () => {
    if (!liveApi) return;
    try {
      await stopAllLabFaults();
      setLabStatus("Stopped all active toy lab faults.");
      setLabActive([]);
    } catch (e) {
      setLabStatus(`Error: ${String(e)}`);
    }
  };

  if (loading) {
    return <main>Loading FaultLine workbench…</main>;
  }
  if (error || !bundle) {
    return (
      <main>
        <div className="card">
          <h2>Failed to load workbench data</h2>
          <p className="mono">{error ?? "Unknown error"}</p>
        </div>
      </main>
    );
  }

  const filteredCases = bundle.cases.filter(
    (c) => suiteFilter === "ALL" || c.suite === suiteFilter
  );
  const selectedOffsetProbe =
    currentCase?.trust.offset_sweep.find((p) => p.offset_s === alarmOffset) ??
    currentCase?.trust.offset_sweep[3];

  const suiteReport = bundle.evaluation_summary?.suites?.[benchSuite];
  const suiteMeta = bundle.evaluation_summary?.suite_metadata?.[benchSuite];

  return (
    <div className="app-shell">
      <div className="replay-banner" role="status">
        <span>
          <strong>{liveApi ? "Local Live API Connected" : "Replay of precomputed results"}</strong>{" "}
          — Seeded real RCAEval sample (seed {bundle.selection_seed}, includes failure cases)
        </span>
        <span className="mono">source commit: {bundle.source_commit}</span>
      </div>

      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" aria-hidden="true" />
          FaultLine
          <span className="muted" style={{ fontWeight: 400 }}>
            Microservice RCA Workbench
          </span>
        </div>
        <nav className="nav" aria-label="Primary navigation">
          {(
            [
              ["cases", "Cases"],
              ["investigation", "Investigation"],
              ["trust", "Trust Lab"],
              ["benchmark", "Benchmark"],
              ["lab", "Live Lab"],
              ["about", "About"],
            ] as [TabId, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              className={tab === id ? "active" : ""}
              onClick={() => setTab(id)}
              aria-current={tab === id ? "page" : undefined}
            >
              {label}
            </button>
          ))}
          <button
            className="btn"
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            aria-label="Toggle color theme"
          >
            {theme === "light" ? "Dark" : "Light"}
          </button>
        </nav>
      </header>

      <main>
        {tab === "cases" && (
          <div className="card">
            <div className="controls" style={{ justifyContent: "space-between" }}>
              <div>
                <h2 style={{ marginBottom: 2 }}>Incident Cases (Opaque IDs)</h2>
                <div className="muted">
                  Ground truth stays hidden until you click &ldquo;Reveal&rdquo; inside Investigation.
                </div>
              </div>
              <label>
                Suite:{" "}
                <select value={suiteFilter} onChange={(e) => setSuiteFilter(e.target.value)}>
                  <option value="ALL">All ({bundle.cases.length})</option>
                  <option value="RE2">RE2</option>
                  <option value="RE3">RE3</option>
                </select>
              </label>
            </div>
            <table>
              <thead>
                <tr>
                  <th>Opaque ID</th>
                  <th>Suite</th>
                  <th>System</th>
                  <th>Services</th>
                  <th>Window</th>
                  <th>Modalities</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {filteredCases.map((c) => (
                  <tr
                    key={c.opaque_id}
                    className="clickable"
                    onClick={() => {
                      setSelectedCaseId(c.opaque_id);
                      setTab("investigation");
                    }}
                  >
                    <td className="mono">{c.opaque_id}</td>
                    <td>
                      <span className="badge accent">{c.suite}</span>
                    </td>
                    <td>{c.system_name}</td>
                    <td>{c.n_services}</td>
                    <td>{c.duration_s} s</td>
                    <td>
                      <span className="badge">metrics</span>{" "}
                      {c.has_logs && <span className="badge">logs</span>}{" "}
                      {c.has_traces && <span className="badge">traces</span>}
                    </td>
                    <td>
                      <button className="btn">Investigate</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {tab === "investigation" && currentCase && currentRanking && (
          <>
            <div className="card">
              <div className="controls" style={{ justifyContent: "space-between", marginBottom: 0 }}>
                <div className="controls" style={{ marginBottom: 0 }}>
                  <label>
                    Case:{" "}
                    <select
                      value={currentCase.opaque_id}
                      onChange={(e) => setSelectedCaseId(e.target.value)}
                    >
                      {bundle.cases.map((c) => (
                        <option key={c.opaque_id} value={c.opaque_id}>
                          {c.opaque_id} ({c.suite} · {c.system_name})
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Method:{" "}
                    <select value={method} onChange={(e) => setMethod(e.target.value)}>
                      {METHODS.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <div className="controls" style={{ marginBottom: 0 }}>
                  <button
                    className="btn primary"
                    onClick={() =>
                      setRevealedIds((prev) => ({
                        ...prev,
                        [currentCase.opaque_id]: !prev[currentCase.opaque_id],
                      }))
                    }
                  >
                    {isRevealed ? "Hide Ground Truth" : "Reveal"}
                  </button>
                  <button className="btn" onClick={downloadReport}>
                    Download Report (.md)
                  </button>
                </div>
              </div>
              {isRevealed && (
                <div
                  style={{
                    marginTop: 10,
                    padding: "8px 10px",
                    borderRadius: 6,
                    background: "var(--surface-alt)",
                  }}
                >
                  <strong>Ground Truth (Revealed):</strong>{" "}
                  <span className="mono">{currentCase.ground_truth.root_cause_service}</span>{" "}
                  (mapped: <span className="mono">{currentCase.ground_truth.mapped_root_cause_service}</span>) ·
                  Fault: <strong>{currentCase.ground_truth.fault_description}</strong> · True inject time:{" "}
                  <span className="mono">+{currentCase.ground_truth.inject_offset_s}s</span>
                </div>
              )}
            </div>

            <div className="grid-2">
              <div className="card">
                <h3>Anomaly Timeline &amp; Estimated Onset Band</h3>
                <div className="muted" style={{ marginBottom: 6 }}>
                  MAP onset: +{currentCase.timeline.onset.map_rel_s}s (80% band: +
                  {currentCase.timeline.onset.ci_low_rel_s}s to +
                  {currentCase.timeline.onset.ci_high_rel_s}s)
                </div>
                <EChartBox option={timelineOption} theme={theme} />
              </div>

              <div className="card">
                <h3>Service Dependency Graph (from Traces)</h3>
                {currentCase.graph.has_traces && currentCase.graph.edges.length > 0 ? (
                  <ServiceGraph
                    nodes={currentCase.graph.nodes}
                    edges={currentCase.graph.edges}
                    topSuspect={currentRanking.ranking[0]?.service}
                    theme={theme}
                  />
                ) : (
                  <div className="muted" style={{ padding: 20 }}>
                    No trace spans available for this system ({currentCase.system_name}). Graph ranker
                    explicitly falls back to metric-only BARO-IQR.
                  </div>
                )}
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3>Ranked Suspects ({method})</h3>
                <table>
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Service</th>
                      <th>Score</th>
                      <th>Relative</th>
                    </tr>
                  </thead>
                  <tbody>
                    {currentRanking.ranking.slice(0, 8).map((r, i) => {
                      const topScore = currentRanking.ranking[0]?.score || 1;
                      const pct = Math.max(2, Math.min(100, (r.score / topScore) * 100));
                      return (
                        <tr key={r.service}>
                          <td>{i + 1}</td>
                          <td className="mono">{r.service}</td>
                          <td className="mono">{r.score.toFixed(4)}</td>
                          <td>
                            <span className="bar-track">
                              <span className="bar-fill" style={{ width: `${pct}%` }} />
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="card">
                <h3>Deterministic Evidence (Top 3 Suspects, No LLM)</h3>
                {currentRanking.evidence.slice(0, 3).map((ev) => (
                  <div key={ev.service} className="evidence-item">
                    <div>
                      <strong>
                        #{ev.rank} <span className="mono">{ev.service}</span>
                      </strong>
                    </div>
                    <p style={{ margin: "4px 0 6px 0", fontSize: 13 }}>{ev.summary}</p>
                    {ev.changed_metrics.length > 0 && (
                      <div className="muted">
                        Top metric: <span className="mono">{ev.changed_metrics[0].metric}</span> (pre{" "}
                        {ev.changed_metrics[0].pre_median} → post {ev.changed_metrics[0].post_median}, z=
                        {ev.changed_metrics[0].robust_z})
                      </div>
                    )}
                    {ev.new_log_templates.length > 0 && (
                      <div className="muted mono" style={{ marginTop: 3 }}>
                        Log spike ({ev.new_log_templates[0].pre_count}→{ev.new_log_templates[0].post_count}):{" "}
                        {ev.new_log_templates[0].template.slice(0, 90)}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </>
        )}

        {tab === "trust" && currentCase && (
          <>
            <div className="card">
              <h2>Trust Stress-Testing Lab — {currentCase.opaque_id}</h2>
              <div className="controls">
                <label style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <span>
                    Alarm Offset: <strong className="mono">{alarmOffset >= 0 ? "+" : ""}{alarmOffset} s</strong>
                  </span>
                  <input
                    type="range"
                    min={-120}
                    max={120}
                    step={30}
                    value={alarmOffset}
                    onChange={(e) => setAlarmOffset(Number(e.target.value))}
                    aria-label="Alarm offset in seconds"
                  />
                </label>
                {selectedOffsetProbe && (
                  <span className="badge accent">
                    Top-1 at {alarmOffset >= 0 ? "+" : ""}{alarmOffset}s: {selectedOffsetProbe.top1_service} (baseline #1 rank: #
                    {selectedOffsetProbe.baseline_top1_rank}, corr={selectedOffsetProbe.rank_correlation})
                  </span>
                )}
              </div>
              <EChartBox option={trustCurveOption} theme={theme} height={260} />
            </div>

            <div className="grid-2">
              <div className="card">
                <h3>Modality Drop-Out Stress Test</h3>
                <table>
                  <thead>
                    <tr>
                      <th>Configuration</th>
                      <th>Top-1 Suspect</th>
                      <th>Baseline #1 Rank</th>
                    </tr>
                  </thead>
                  <tbody>
                    {currentCase.trust.modality_ablation.map((m) => (
                      <tr key={m.config}>
                        <td className="mono">{m.config}</td>
                        <td className="mono">{m.top1_service}</td>
                        <td>#{m.baseline_top1_rank}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="card">
                <h3>Seeded Noise Perturbation</h3>
                <table>
                  <thead>
                    <tr>
                      <th>Noise Sigma</th>
                      <th>Top-1 Suspect</th>
                      <th>Baseline #1 Rank</th>
                    </tr>
                  </thead>
                  <tbody>
                    {currentCase.trust.noise_sweep.map((n) => (
                      <tr key={n.noise_sigma}>
                        <td className="mono">{n.noise_sigma.toFixed(2)}σ</td>
                        <td className="mono">{n.top1_service}</td>
                        <td>#{n.baseline_top1_rank}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {tab === "benchmark" && suiteReport && (
          <>
            <div className="card">
              <div className="controls" style={{ justifyContent: "space-between", marginBottom: 8 }}>
                <div>
                  <h2 style={{ marginBottom: 2 }}>RCAEval Benchmark Results ({benchSuite})</h2>
                  <div className="muted">
                    Loaded: {suiteMeta?.loaded_cases} cases · 95% cluster bootstrap CIs (B=1000, cluster=(system, service, fault))
                  </div>
                </div>
                <div className="nav">
                  {(["RE2", "RE3", "RE1"] as const).map((s) => (
                    <button
                      key={s}
                      className={benchSuite === s ? "active" : ""}
                      onClick={() => setBenchSuite(s)}
                    >
                      {s} {s === "RE2" ? "(Primary)" : s === "RE3" ? "(Code Faults)" : "(Dev)"}
                    </button>
                  ))}
                </div>
              </div>

              <table>
                <thead>
                  <tr>
                    <th>Method</th>
                    <th>Est. AC@1 (95% CI)</th>
                    <th>Est. AC@3</th>
                    <th>Est. Avg@5</th>
                    <th>Oracle AC@1</th>
                    <th>Median / p95 ms</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(suiteReport.estimated_onset).map(([m, v]: [string, any]) => {
                    const ora = suiteReport.oracle_onset?.[m];
                    return (
                      <tr key={m}>
                        <td className="mono">{m}</td>
                        <td className="mono">
                          <strong>{v.ac1.mean.toFixed(3)}</strong> [{v.ac1.ci_low.toFixed(3)}, {v.ac1.ci_high.toFixed(3)}]
                        </td>
                        <td className="mono">{v.ac3.mean.toFixed(3)}</td>
                        <td className="mono">{v.avg5.mean.toFixed(3)}</td>
                        <td className="mono">{ora ? ora.ac1.mean.toFixed(3) : "-"}</td>
                        <td className="mono">
                          {v.runtime_ms_median} / {v.runtime_ms_p95}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3>Alarm-Offset Accuracy Curve ({benchSuite})</h3>
                <div className="muted" style={{ marginBottom: 6 }}>
                  Late alarms (+30s to +120s) collapse non-robust N-Sigma while BARO-IQR &amp; Ensemble hold steady.
                </div>
                <EChartBox option={benchOffsetOption} theme={theme} height={270} />
              </div>

              <div className="card">
                <h3>Failures Gallery (Real Misranked Cases)</h3>
                <div className="muted" style={{ marginBottom: 8 }}>
                  Cases where ensemble_marginalised missed Top-1 under estimated onset. Click to inspect.
                </div>
                <table>
                  <thead>
                    <tr>
                      <th>Opaque ID</th>
                      <th>Suite</th>
                      <th>System</th>
                      <th>Ensemble Top-1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {bundle.cases
                      .filter((c) => c.is_failure_case)
                      .map((c) => (
                        <tr
                          key={c.opaque_id}
                          className="clickable"
                          onClick={() => {
                            setSelectedCaseId(c.opaque_id);
                            setTab("investigation");
                          }}
                        >
                          <td className="mono">{c.opaque_id}</td>
                          <td>{c.suite}</td>
                          <td>{c.system_name}</td>
                          <td className="mono">
                            {c.rankings.ensemble_marginalised?.ranking[0]?.service ?? "-"}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {tab === "lab" && (
          <div className="card">
            <h2>Live Chaos Lab (Toy Local Environment)</h2>
            <p className="muted">
              Runs 5 local FastAPI services (gateway, orders, inventory, payments, storage) without Docker via{" "}
              <span className="mono">python lab/run_lab.py</span>. Faults are bounded (max 120 s) and expire automatically.
              Results from this lab are explicitly labelled as a toy environment.
            </p>
            <div className="controls">
              <label>
                Service:{" "}
                <select value={labService} onChange={(e) => setLabService(e.target.value)}>
                  {["gateway", "orders", "inventory", "payments", "storage"].map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Fault:{" "}
                <select value={labFaultType} onChange={(e) => setLabFaultType(e.target.value)}>
                  {["latency", "error_rate", "cpu", "memory"].map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Intensity:{" "}
                <input
                  type="number"
                  min={0.5}
                  max={10}
                  step={0.5}
                  value={labIntensity}
                  onChange={(e) => setLabIntensity(Number(e.target.value))}
                  style={{ width: 68 }}
                />
              </label>
              <label>
                Duration (s):{" "}
                <input
                  type="number"
                  min={5}
                  max={120}
                  step={5}
                  value={labDuration}
                  onChange={(e) => setLabDuration(Number(e.target.value))}
                  style={{ width: 68 }}
                />
              </label>
              <button className="btn primary" onClick={handleInjectFault}>
                Inject Bounded Fault
              </button>
              <button className="btn danger" onClick={handleStopAll}>
                Stop All Faults
              </button>
            </div>
            {labStatus && <p className="mono">{labStatus}</p>}
            {labActive.length > 0 && (
              <pre className="mono">{JSON.stringify(labActive, null, 2)}</pre>
            )}
          </div>
        )}

        {tab === "about" && (
          <div className="card">
            <h2>Method &amp; Limitations</h2>
            <p>
              <strong>FaultLine</strong> is an open-source microservice root-cause analysis workbench built by{" "}
              <strong>Harikrishnaa S</strong> (<span className="mono">harikrishn-dev</span>). Given telemetry around an
              incident without ground-truth fault times, it estimates fault onset via per-series robust CUSUM, ranks
              candidate services using statistical, graph-based, learned (LOSO), and ensemble rankers, synthesises
              deterministic template-based evidence (no LLM), and stress-tests ranking trust under alarm-time shifts,
              modality drops, and noise.
            </p>
            <h3>Honest Findings &amp; Limits</h3>
            <ul>
              <li>
                <strong>Late-alarm robustness:</strong> When alarms fire 60–120 s late on RE2, non-robust N-Sigma
                collapses from 0.858 to 0.160 (+60 s) and 0.096 (+120 s), while BARO-IQR and the ensemble hold 0.845–0.854
                at +60 s.
              </li>
              <li>
                <strong>Negative/flat results:</strong> Onset marginalisation tied MAP point-onset evaluation on RE2 and
                RE3, and on RE3 code-level faults both LOSO GBDT (0.845 AC@1) and alert-count (0.803 AC@1) beat the
                fixed-weight ensemble (0.704 AC@1).
              </li>
              <li>
                <strong>Dataset attribution:</strong> Evaluated on RCAEval (Pham et al., arXiv:2412.17015, MIT License).
                The three benchmark systems repeat across RE1/RE2/RE3.
              </li>
            </ul>
          </div>
        )}
      </main>
    </div>
  );
}
