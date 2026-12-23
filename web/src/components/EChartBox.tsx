import { useEffect, useRef } from "react";
import * as echarts from "echarts";

interface Props {
  option: echarts.EChartsOption;
  theme: "light" | "dark";
  height?: number;
}

export function EChartBox({ option, theme, height = 310 }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const chart = echarts.init(ref.current, theme === "dark" ? "dark" : undefined);
    chart.setOption({
      backgroundColor: "transparent",
      ...option,
    });
    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.dispose();
    };
  }, [option, theme]);

  return <div ref={ref} className="chart-box" style={{ height }} />;
}
