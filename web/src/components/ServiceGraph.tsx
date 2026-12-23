import { useEffect, useRef } from "react";
import cytoscape from "cytoscape";

interface Props {
  nodes: { id: string }[];
  edges: {
    caller: string;
    callee: string;
    latency_ratio: number;
    post_error_rate: number;
  }[];
  topSuspect?: string;
  theme: "light" | "dark";
}

export function ServiceGraph({ nodes, edges, topSuspect, theme }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const elements: cytoscape.ElementDefinition[] = [
      ...nodes.map((n) => ({
        data: { id: n.id, label: n.id, isTop: n.id === topSuspect ? 1 : 0 },
      })),
      ...edges.map((e, i) => ({
        data: {
          id: `e_${i}`,
          source: e.caller,
          target: e.callee,
          label: e.latency_ratio >= 1.5 ? `${e.latency_ratio.toFixed(1)}x` : "",
          degraded: e.latency_ratio >= 2.0 || e.post_error_rate > 0.05 ? 1 : 0,
        },
      })),
    ];

    const cy = cytoscape({
      container: ref.current,
      elements,
      layout: { name: "breadthfirst", directed: true, padding: 18 },
      style: [
        {
          selector: "node",
          style: {
            label: "data(label)",
            "font-size": 10,
            color: theme === "dark" ? "#f1f5f9" : "#0f172a",
            "background-color": theme === "dark" ? "#334155" : "#cbd5e1",
            width: 24,
            height: 24,
            "text-valign": "bottom",
            "text-margin-y": 4,
          },
        },
        {
          selector: "node[isTop = 1]",
          style: {
            "background-color": "#2563eb",
            width: 30,
            height: 30,
            "font-weight": "bold",
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.5,
            "line-color": theme === "dark" ? "#475569" : "#94a3b8",
            "target-arrow-color": theme === "dark" ? "#475569" : "#94a3b8",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            label: "data(label)",
            "font-size": 9,
            color: theme === "dark" ? "#cbd5e1" : "#334155",
          },
        },
        {
          selector: "edge[degraded = 1]",
          style: {
            width: 2.5,
            "line-color": "#dc2626",
            "target-arrow-color": "#dc2626",
          },
        },
      ],
    });

    return () => cy.destroy();
  }, [nodes, edges, topSuspect, theme]);

  return <div ref={ref} className="graph-box" aria-label="Service call dependency graph" />;
}
