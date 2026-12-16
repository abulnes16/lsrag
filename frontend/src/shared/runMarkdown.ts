import { formatDuration } from "@/shared/format";
import { formatDelta, METRIC_ROWS, metricOf } from "@/shared/metrics";
import { modeLabel, systemLabel } from "@/shared/rag";
import type { ColumnResult, ExperimentRun } from "@/models";

function columnMarkdown(result: ColumnResult): string {
  const lines: string[] = [];
  if (result.roundTripMs != null) {
    lines.push(`*Round-trip (client-measured, includes network): ${formatDuration(result.roundTripMs)}*`, "");
  }
  if (result.status === "error") {
    lines.push(result.error || "This system did not return an answer.");
  } else if (result.status === "pending") {
    lines.push("Still running.");
  } else {
    lines.push(result.text || "No answer.");
  }
  if (result.contexts && result.contexts.length > 0) {
    lines.push("", `### Retrieved chunks (${result.contexts.length})`);
    result.contexts.forEach((chunk, index) => {
      lines.push("", `${index + 1}. ${chunk}`);
    });
  }
  return lines.join("\n");
}

export function formatRunMarkdown(run: ExperimentRun): string {
  const lines = [
    `# Run ${run.number}`,
    "",
    `**Question:** ${run.query}`,
    "",
  ];

  if (run.reference.trim()) {
    lines.push(`**Reference:** ${run.reference}`, "");
  }

  lines.push(
    `**LightRAG mode:** ${modeLabel(run.mode)}`,
    `**Run type:** ${run.action === "evaluate" ? "Answers and metrics" : "Answers only"}`,
    "",
  );

  if (run.evaluationRoundTripMs != null) {
    lines.push(
      `**Evaluation round-trip (client-measured, includes network):** ${formatDuration(run.evaluationRoundTripMs)}`,
      "",
    );
  }

  if (run.error) {
    lines.push(`**Run error:** ${run.error}`, "");
  }

  lines.push(
    "## NaiveRAG",
    "",
    columnMarkdown(run.naive),
    "",
    `## ${systemLabel("lightrag", run.mode)}`,
    "",
    columnMarkdown(run.lightrag),
    "",
  );

  if (run.action === "evaluate" && run.metrics) {
    lines.push(
      "## Metrics",
      "",
      "Higher is better for every metric. Delta is LightRAG minus NaiveRAG.",
      "",
      "| Metric | NaiveRAG | LightRAG | Delta |",
      "| --- | ---: | ---: | ---: |",
    );
    for (const row of METRIC_ROWS) {
      const naive = metricOf(run.metrics.naive, row.key);
      const light = metricOf(run.metrics.lightrag, row.key);
      const delta = formatDelta(naive.value, light.value);
      const naiveText = naive.value == null ? "—" : naive.value.toFixed(4);
      const lightText = light.value == null ? "—" : light.value.toFixed(4);
      lines.push(`| ${row.label} | ${naiveText} | ${lightText} | ${delta.exact} |`);
    }
    lines.push("");
  }

  return lines.join("\n");
}
