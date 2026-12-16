import type { ServiceMetrics } from "@/models";

export const METRIC_ROWS = [
  {
    key: "faithfulness",
    label: "Faithfulness",
    short: "Faith.",
    description: "Factual consistency of the generated answer with the retrieved text.",
  },
  {
    key: "recall",
    label: "Context recall",
    short: "Recall",
    description: "How much of the reference shows up in the retrieved text.",
  },
  {
    key: "relevancy",
    label: "Answer relevancy",
    short: "Relev.",
    description: "How well the answer addresses the question.",
  },
  {
    key: "ndcg",
    label: "NDCG",
    short: "NDCG",
    description: "Ranking quality of the retrieved text using similarity to the reference.",
  },
] as const;

export type MetricKey = (typeof METRIC_ROWS)[number]["key"];

export interface ParsedMetric {
  value: number | null;
  reason?: string;
  error?: string;
}

export function readMetric(input: unknown): ParsedMetric {
  if (typeof input === "number") {
    return Number.isFinite(input) ? { value: input } : { value: null };
  }
  if (!input || typeof input !== "object") return { value: null };

  const record = input as Record<string, unknown>;
  if (typeof record.error === "string" && record.error.trim()) {
    return { value: null, error: record.error };
  }

  const raw = "_value" in record ? record._value : "value" in record ? record.value : null;
  const value = typeof raw === "number" && Number.isFinite(raw) ? raw : null;
  const reason = typeof record.reason === "string" && record.reason.trim() ? record.reason : undefined;
  return { value, reason };
}

export function metricOf(metrics: ServiceMetrics | undefined, key: MetricKey): ParsedMetric {
  return readMetric(metrics?.[key]);
}

export interface DeltaInfo {
  text: string;
  exact: string;
  sr: string;
  direction: "up" | "down" | "tie" | "na";
}

export function formatDelta(naive: number | null, light: number | null): DeltaInfo {
  if (naive == null || light == null) {
    return { text: "—", exact: "—", sr: "Not available", direction: "na" };
  }

  const delta = light - naive;
  const exact = `${delta > 0 ? "+" : ""}${delta.toFixed(4)}`;
  if (Math.abs(delta) < 0.005) {
    return { text: "0.00", exact, sr: "LightRAG tied with NaiveRAG", direction: "tie" };
  }

  const text = `${delta > 0 ? "+" : ""}${delta.toFixed(2)}`;
  if (delta > 0) {
    return { text, exact, sr: `LightRAG higher by ${delta.toFixed(2)}`, direction: "up" };
  }
  return { text, exact, sr: `LightRAG lower by ${Math.abs(delta).toFixed(2)}`, direction: "down" };
}
