"""Downloadable Markdown incident report generator."""

from __future__ import annotations

from faultline.evidence.builder import ServiceEvidence
from faultline.ingest.schema import IncidentCase
from faultline.onset.cusum import OnsetDistribution
from faultline.rankers.base import RankingResult
from faultline.trust.stress import TrustLabReport


def render_incident_markdown(
    case: IncidentCase,
    onset: OnsetDistribution,
    ranking: RankingResult,
    evidences: list[ServiceEvidence],
    trust: TrustLabReport | None = None,
) -> str:
    """Render a deterministic Markdown incident report with timeline, suspects, evidence, and limits."""
    lines: list[str] = [
        f"# Incident Analysis Report: `{case.opaque_id}`",
        "",
        "## 1. Incident Window & Estimated Onset",
        f"- **System**: {case.metadata.get('system_name', case.system)} (`{case.suite}`)",
        f"- **Window Duration**: {case.duration_s:.0f} s ({len(case.services)} services)",
        f"- **Modalities Present**: metrics=yes, logs={'yes' if case.has_logs else 'no'}, traces={'yes' if case.has_traces else 'no'}",
        f"- **Estimated Onset (MAP)**: `+{onset.map_onset_s - case.time_start_s:.0f} s` into window (Unix `{onset.map_onset_s:.0f}`)",
        f"- **80% Onset Uncertainty Band**: `+{onset.ci_low_s - case.time_start_s:.0f} s` to `+{onset.ci_high_s - case.time_start_s:.0f} s` ({onset.n_anomalous_series} anomalous metric series)",
        f"- **Ranking Method**: `{ranking.method}`",
        "",
        "## 2. Ranked Suspects",
        "",
        "| Rank | Service | Score | Primary Signal |",
        "| ---: | :--- | ---: | :--- |",
    ]

    for ev in evidences:
        top_sig = (
            f"{ev.changed_metrics[0].metric} (z={ev.changed_metrics[0].robust_z:.1f})"
            if ev.changed_metrics
            else "no strong metric shift"
        )
        lines.append(f"| {ev.rank} | `{ev.service}` | {ev.score:.4f} | {top_sig} |")

    lines.extend(["", "## 3. Deterministic Evidence"])
    for ev in evidences[:3]:
        lines.extend(["", f"### #{ev.rank} `{ev.service}` (score `{ev.score:.4f}`)", "", ev.summary])
        if ev.changed_metrics:
            lines.append("")
            lines.append("| Metric | Pre Median | Post Median | Post p95 | Robust Z | % Change |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
            for m in ev.changed_metrics:
                lines.append(
                    f"| `{m.metric}` | {m.pre_median:.4g} | {m.post_median:.4g} | {m.post_p95:.4g} | {m.robust_z:.2f} | {m.pct_change:+.1f}% |"
                )
        if ev.new_log_templates:
            lines.append("")
            lines.append("**Spiking / New Log Templates:**")
            for lg in ev.new_log_templates:
                tag = "NEW" if lg.is_new_post_onset else "SPIKE"
                lines.append(f"- [{tag}] (`{lg.pre_count}` -> `{lg.post_count}`): `{lg.template}`")
        if ev.degraded_trace_edges:
            lines.append("")
            lines.append("**Degraded Trace Edges:**")
            for te in ev.degraded_trace_edges:
                lines.append(
                    f"- `{te.caller} -> {te.callee}`: p95 `{te.pre_p95_ms:.1f} ms` -> `{te.post_p95_ms:.1f} ms` "
                    f"({te.latency_ratio:.1f}x), post error rate `{te.post_error_rate * 100:.1f}%`"
                )

    if trust is not None:
        lines.extend(
            [
                "",
                "## 4. Trust Stress-Test Summary",
                f"Baseline top-1 suspect: `{trust.baseline_top1}`.",
                "",
                "| Alarm Offset (s) | Top-1 Suspect | Baseline Top-1 Rank | Spearman Corr |",
                "| ---: | :--- | ---: | ---: |",
            ]
        )
        for p in trust.offset_sweep:
            lines.append(
                f"| {p.offset_s:+d} | `{p.top1_service}` | #{p.baseline_top1_rank} | {p.rank_correlation:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Limits & Interpretation Notes",
            "- Scores reflect statistical deviation and call-graph propagation, not causal proof.",
            "- Onset estimation assumes the first 2 minutes of the window represent pre-fault baseline behaviour.",
            "- When trace data is absent (e.g. Sock Shop or RE1), graph ranking falls back to metric-only BARO-IQR.",
            "- Explanations are generated strictly from computed telemetry values using deterministic templates (no LLM).",
        ]
    )
    return "\n".join(lines) + "\n"
