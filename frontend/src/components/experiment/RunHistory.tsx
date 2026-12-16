"use client";

import { useState } from "react";
import { Button } from "@/components/ui/Button";
import { truncate } from "@/shared/format";
import { cn } from "@/shared/cn";
import { formatDelta, METRIC_ROWS, metricOf } from "@/shared/metrics";
import { modeLabel } from "@/shared/rag";
import type { ExperimentRun } from "@/models";

interface RunHistoryProps {
  runs: ExperimentRun[];
  selectedId: string | null;
  pending: boolean;
  onSelect: (id: string) => void;
  onClear: () => void;
}

export function RunHistory({ runs, selectedId, pending, onSelect, onClear }: RunHistoryProps) {
  const [confirming, setConfirming] = useState(false);
  if (runs.length === 0) return null;

  return (
    <section aria-labelledby="run-history-heading" className="space-y-3">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <h2 id="run-history-heading" className="text-base font-semibold text-text">
          Run history
        </h2>
        {confirming ? (
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-sm text-text-muted">Clear every run in this session?</p>
            <Button
              variant="danger"
              disabled={pending}
              onClick={() => {
                onClear();
                setConfirming(false);
              }}
            >
              Clear history
            </Button>
            <Button variant="ghost" onClick={() => setConfirming(false)}>
              Cancel
            </Button>
          </div>
        ) : (
          <Button variant="ghost" disabled={pending} onClick={() => setConfirming(true)}>
            Clear history
          </Button>
        )}
      </div>
      <ul className="space-y-2">
        {runs.map((run) => {
          const selected = run.id === selectedId;
          return (
            <li key={run.id}>
              <button
                type="button"
                onClick={() => onSelect(run.id)}
                aria-current={selected ? "true" : undefined}
                className={cn(
                  "w-full rounded-lg border px-3 py-3 text-left",
                  selected ? "border-focus bg-surface-2" : "border-border bg-surface hover:bg-surface-2",
                )}
              >
                <span className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                  <span className="font-medium text-text">Run {run.number}</span>
                  <span className="text-sm text-text-muted">{modeLabel(run.mode)}</span>
                  <span className="text-sm text-text-muted">{run.action === "evaluate" ? "Evaluated" : "Answers only"}</span>
                </span>
                <span className="mt-1 block text-sm text-text">{truncate(run.query, 140)}</span>
                {run.action === "evaluate" && run.metrics ? (
                  <span className="mt-1 block text-xs text-text-muted">{headline(run)}</span>
                ) : null}
                {run.error ? <span className="mt-1 block text-xs text-danger">Failed</span> : null}
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function headline(run: ExperimentRun): string {
  return METRIC_ROWS.map((row) => {
    const naive = metricOf(run.metrics?.naive, row.key).value;
    const light = metricOf(run.metrics?.lightrag, row.key).value;
    return `${row.short} ${formatDelta(naive, light).text}`;
  }).join(" · ");
}
