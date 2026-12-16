"use client";

import { Alert } from "@/components/ui/Alert";
import { Button } from "@/components/ui/Button";
import { Skeleton } from "@/components/ui/Skeleton";
import { cn } from "@/shared/cn";
import { formatDelta, METRIC_ROWS, metricOf, type ParsedMetric } from "@/shared/metrics";
import { modeLabel, systemLabel } from "@/shared/rag";
import type { ExperimentRun } from "@/models";

interface MetricsTableProps {
  run: ExperimentRun | null;
  onRetry: () => void;
}

export default function MetricsTable({ run, onRetry }: MetricsTableProps) {
  if (!run) {
    return (
      <section className="rounded-xl border border-border bg-surface px-4 py-6 md:px-6" aria-labelledby="metrics-heading">
        <h2 id="metrics-heading" className="text-base font-semibold text-text">
          Metrics
        </h2>
        <p className="mt-2 max-w-2xl text-sm text-text-muted">
          No metrics yet. Add a reference and choose Compare + evaluate.
        </p>
      </section>
    );
  }

  const loading = run.action === "evaluate" && run.naive.status === "pending";
  const lightHeader = systemLabel("lightrag", run.mode);
  const summary = `Run ${run.number}, LightRAG mode ${modeLabel(run.mode)}. ${
    run.action === "evaluate"
      ? "Evaluated against the reference. Higher is better for every metric."
      : "This run compared answers only."
  }`;

  return (
    <section className="rounded-xl border border-border bg-surface" aria-labelledby="metrics-heading">
      <div className="border-b border-border px-4 py-4 md:px-6">
        <h2 id="metrics-heading" className="text-base font-semibold text-text">
          Metrics
        </h2>
        <p className="mt-1 text-sm text-text-muted">{summary}</p>
      </div>

      {loading ? (
        <div role="status" className="space-y-3 px-4 py-4 md:px-6">
          <p className="text-sm text-text-muted">Computing metrics…</p>
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-10 w-full" />
        </div>
      ) : null}

      {!loading && run.action === "evaluate" && run.error ? (
        <div className="px-4 py-4 md:px-6">
          <p className="text-sm text-text-muted">Metrics were not computed because the evaluation failed. Use Retry above.</p>
        </div>
      ) : null}

      {!loading && run.action !== "evaluate" ? (
        <div className="px-4 py-4 md:px-6">
          <p className="max-w-2xl text-sm text-text-muted">
            This run compared answers only. Add a reference and choose Compare + evaluate to score them.
          </p>
        </div>
      ) : null}

      {!loading && run.action === "evaluate" && !run.error && !run.metrics ? (
        <div className="space-y-3 px-4 py-4 md:px-6">
          <Alert
            title="Metrics were not computed"
            action={
              <Button variant="secondary" onClick={onRetry}>
                Retry
              </Button>
            }
          >
            The evaluation did not return scores.
          </Alert>
        </div>
      ) : null}

      {!loading && run.action === "evaluate" && run.metrics ? (
        <>
          <table className="hidden w-full text-left text-sm md:table">
            <caption className="sr-only">{summary} Delta is LightRAG minus NaiveRAG.</caption>
            <thead className="border-b border-border text-text-muted">
              <tr>
                <th scope="col" className="px-6 py-3 font-medium">
                  Metric
                </th>
                <th scope="col" className="px-4 py-3 text-right font-medium">
                  NaiveRAG
                </th>
                <th scope="col" className="px-4 py-3 text-right font-medium">
                  {lightHeader}
                </th>
                <th scope="col" className="px-6 py-3 text-right font-medium">
                  Δ (LightRAG − NaiveRAG)
                </th>
              </tr>
            </thead>
            <tbody>
              {METRIC_ROWS.map((row) => {
                const naive = metricOf(run.metrics?.naive, row.key);
                const light = metricOf(run.metrics?.lightrag, row.key);
                return (
                  <tr key={row.key} className="border-b border-border last:border-0">
                    <th scope="row" className="px-6 py-4 align-top font-medium text-text">
                      <div>{row.label}</div>
                      <p className="mt-1 max-w-md text-xs font-normal text-text-muted">{row.description}</p>
                    </th>
                    <td className="px-4 py-4 text-right align-top">
                      <MetricValue parsed={naive} tone="naive" />
                    </td>
                    <td className="px-4 py-4 text-right align-top">
                      <MetricValue parsed={light} tone="light" />
                    </td>
                    <td className="px-6 py-4 text-right align-top">
                      <Delta naive={naive.value} light={light.value} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          <ul className="divide-y divide-border md:hidden">
            {METRIC_ROWS.map((row) => {
              const naive = metricOf(run.metrics?.naive, row.key);
              const light = metricOf(run.metrics?.lightrag, row.key);
              return (
                <li key={row.key} className="px-4 py-4">
                  <h3 className="font-medium text-text">{row.label}</h3>
                  <p className="mt-1 text-sm text-text-muted">{row.description}</p>
                  <dl className="mt-3 grid grid-cols-3 gap-2">
                    <div>
                      <dt className="text-xs text-text-muted">NaiveRAG</dt>
                      <dd className="mt-1">
                        <MetricValue parsed={naive} tone="naive" />
                      </dd>
                    </div>
                    <div>
                      <dt className="text-xs text-text-muted">{lightHeader}</dt>
                      <dd className="mt-1">
                        <MetricValue parsed={light} tone="light" />
                      </dd>
                    </div>
                    <div>
                      <dt className="text-xs text-text-muted">Delta</dt>
                      <dd className="mt-1">
                        <Delta naive={naive.value} light={light.value} />
                      </dd>
                    </div>
                  </dl>
                </li>
              );
            })}
          </ul>
        </>
      ) : null}
    </section>
  );
}

function MetricValue({ parsed, tone }: { parsed: ParsedMetric; tone: "naive" | "light" }) {
  if (parsed.error) {
    return (
      <span className="text-sm text-danger" title={parsed.error}>
        Unavailable
        <span className="sr-only">. {parsed.error}</span>
      </span>
    );
  }
  if (parsed.value == null) {
    return (
      <span className="text-text-muted">
        —<span className="sr-only"> Not available</span>
      </span>
    );
  }
  return (
    <span className="inline-flex flex-col items-end gap-1">
      <span
        className={cn("font-mono text-base tabular-nums", tone === "naive" ? "text-naive" : "text-light")}
        title={parsed.value.toFixed(4)}
      >
        {parsed.value.toFixed(2)}
      </span>
      {parsed.reason ? <span className="max-w-48 text-left text-xs font-normal text-text-muted">{parsed.reason}</span> : null}
    </span>
  );
}

function Delta({ naive, light }: { naive: number | null; light: number | null }) {
  const delta = formatDelta(naive, light);
  const color =
    delta.direction === "up" ? "text-success" : delta.direction === "down" ? "text-danger" : "text-text-muted";
  const arrow = delta.direction === "up" ? "▲" : delta.direction === "down" ? "▼" : "";

  return (
    <span className="inline-flex justify-end">
      <span aria-hidden className={cn("font-mono text-base tabular-nums", color)} title={delta.exact}>
        {delta.text}
        {arrow ? ` ${arrow}` : ""}
      </span>
      <span className="sr-only">{delta.sr}</span>
    </span>
  );
}
