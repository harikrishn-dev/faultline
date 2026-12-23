export interface DemoCase {
  opaque_id: string;
  suite: string;
  system: string;
  system_name: string;
  duration_s: number;
  n_services: number;
  has_logs: boolean;
  has_traces: boolean;
  is_failure_case: boolean;
  timeline: {
    times_rel_s: number[];
    service_anomaly_series: Record<string, number[]>;
    onset: {
      bin_times_rel_s: number[];
      weights: number[];
      map_rel_s: number;
      ci_low_rel_s: number;
      ci_high_rel_s: number;
      n_anomalous_series: number;
    };
  };
  graph: {
    has_traces: boolean;
    nodes: { id: string }[];
    edges: {
      caller: string;
      callee: string;
      call_count: number;
      pre_p95_ms: number;
      post_p95_ms: number;
      latency_ratio: number;
      post_error_rate: number;
    }[];
  };
  rankings: Record<
    string,
    {
      method: string;
      ranking: { service: string; score: number; components: Record<string, number> }[];
      evidence: {
        service: string;
        rank: number;
        score: number;
        component_shares: Record<string, number>;
        changed_metrics: {
          metric: string;
          pre_median: number;
          post_median: number;
          post_p95: number;
          robust_z: number;
          pct_change: number;
        }[];
        new_log_templates: {
          template: string;
          pre_count: number;
          post_count: number;
          is_new_post_onset: boolean;
        }[];
        degraded_trace_edges: {
          caller: string;
          callee: string;
          pre_p95_ms: number;
          post_p95_ms: number;
          latency_ratio: number;
          post_error_rate: number;
        }[];
        summary: string;
      }[];
      metadata: Record<string, unknown>;
    }
  >;
  trust: {
    opaque_id: string;
    method: string;
    base_onset_s: number;
    baseline_top1: string;
    offset_sweep: {
      offset_s: number;
      effective_onset_s: number;
      top1_service: string;
      top3_services: string[];
      baseline_top1_rank: number;
      rank_correlation: number;
    }[];
    modality_ablation: {
      config: string;
      sources: string[];
      top1_service: string;
      top3_services: string[];
      baseline_top1_rank: number;
    }[];
    noise_sweep: {
      noise_sigma: number;
      seed: number;
      top1_service: string;
      top3_services: string[];
      baseline_top1_rank: number;
    }[];
  };
  report_md: string;
  ground_truth: {
    root_cause_service: string;
    mapped_root_cause_service: string;
    fault: string;
    fault_description: string;
    inject_offset_s: number;
  };
}

export interface DemoBundle {
  mode: "precomputed_replay" | "live_api";
  banner: string;
  source_commit: string;
  generated_at_utc: string;
  selection_seed: number;
  cases: DemoCase[];
  evaluation_summary: Record<string, any>;
}

export async function loadWorkbenchData(): Promise<{
  bundle: DemoBundle;
  liveApiAvailable: boolean;
}> {
  let liveApiAvailable = false;
  try {
    const health = await fetch("/api/health", { signal: AbortSignal.timeout(1200) });
    if (health.ok) {
      liveApiAvailable = true;
    }
  } catch {
    liveApiAvailable = false;
  }

  const resp = await fetch("./demo_bundle.json");
  if (!resp.ok) {
    throw new Error(`Failed to load demo_bundle.json (${resp.status})`);
  }
  const raw = (await resp.json()) as Record<string, any>;
  let cases: DemoCase[] = raw.cases ?? [];
  if (!cases.length && Array.isArray(raw.case_files)) {
    cases = await Promise.all(
      raw.case_files.map(async (f: string) => {
        const r = await fetch(`./${f}`);
        if (!r.ok) throw new Error(`Failed to load ${f} (${r.status})`);
        return (await r.json()) as DemoCase;
      }),
    );
  }
  let evaluation_summary: Record<string, any> = raw.evaluation_summary ?? {};
  if (!Object.keys(evaluation_summary).length && typeof raw.eval_summary_file === "string") {
    const r = await fetch(`./${raw.eval_summary_file}`);
    if (!r.ok) throw new Error(`Failed to load ${raw.eval_summary_file} (${r.status})`);
    evaluation_summary = (await r.json()) as Record<string, any>;
  }
  const bundle: DemoBundle = {
    mode: raw.mode,
    banner: raw.banner,
    source_commit: raw.source_commit,
    generated_at_utc: raw.generated_at_utc,
    selection_seed: raw.selection_seed,
    cases,
    evaluation_summary,
  };
  return { bundle, liveApiAvailable };
}

export async function injectLabFault(payload: {
  service: string;
  fault_type: string;
  intensity: number;
  duration_s: number;
}): Promise<Record<string, any>> {
  const resp = await fetch("/api/lab/faults", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`Lab fault injection failed (${resp.status})`);
  }
  return (await resp.json()) as Record<string, any>;
}

export async function stopAllLabFaults(): Promise<Record<string, any>> {
  const resp = await fetch("/api/lab/faults", { method: "DELETE" });
  if (!resp.ok) {
    throw new Error(`Stop-all failed (${resp.status})`);
  }
  return (await resp.json()) as Record<string, any>;
}

export async function getLabIncidents(): Promise<Record<string, any>> {
  const resp = await fetch("/api/lab/incidents");
  if (!resp.ok) {
    throw new Error(`Lab status failed (${resp.status})`);
  }
  return (await resp.json()) as Record<string, any>;
}
