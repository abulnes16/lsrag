"use client";

import { useState } from "react";
import { AnswerColumn } from "@/components/experiment/AnswerColumn";
import { Alert } from "@/components/ui/Alert";
import { Button } from "@/components/ui/Button";
import { formatDuration } from "@/shared/format";
import { modeLabel } from "@/shared/rag";
import type { ExperimentRun } from "@/models";

interface RunViewProps {
  run: ExperimentRun;
  onRetryRun: () => void;
  onRetryColumn: (column: "naive" | "lightrag") => void;
  onCopy: () => Promise<boolean>;
}

export function RunView({ run, onRetryRun, onRetryColumn, onCopy }: RunViewProps) {
  const [tab, setTab] = useState<"naive" | "lightrag">("naive");
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");

  const copy = async () => {
    const ok = await onCopy();
    setCopyState(ok ? "copied" : "failed");
  };

  const naiveId = `run-${run.id}-naive`;
  const lightId = `run-${run.id}-light`;

  return (
    <article className="space-y-4" aria-labelledby={`run-${run.id}-title`}>
      <header className="space-y-2">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <h2 id={`run-${run.id}-title`} className="text-xl font-semibold text-text">
            Run {run.number}
            <span className="ml-2 text-sm font-normal text-text-muted">
              {run.action === "evaluate" ? "Evaluated" : "Answers only"}
            </span>
          </h2>
          <Button variant="ghost" onClick={() => void copy()}>
            {copyState === "copied" ? "Copied" : "Copy run as Markdown"}
          </Button>
        </div>
        <p className="sr-only" role="status">
          {copyState === "copied" ? "Run copied as Markdown." : copyState === "failed" ? "Could not copy the run." : ""}
        </p>
        {copyState === "failed" ? (
          <p className="text-sm text-danger">Could not copy. The browser blocked clipboard access.</p>
        ) : null}
        <p className="max-w-4xl text-base leading-relaxed text-text">{run.query}</p>
        <p className="text-sm text-text-muted">LightRAG mode: {modeLabel(run.mode)}.</p>
        {run.reference.trim() ? (
          <p className="max-w-4xl text-sm leading-relaxed text-text">
            <span className="font-medium">Reference. </span>
            {run.reference}
            {run.action === "compare" ? <span className="text-text-muted"> Metrics were not computed.</span> : null}
          </p>
        ) : null}
        {run.evaluationRoundTripMs != null ? (
          <p className="text-sm text-text-muted">
            Evaluation round-trip{" "}
            <span className="font-mono text-text">{formatDuration(run.evaluationRoundTripMs)}</span>
            {" "}
            client-measured, includes network. This is not model latency.
          </p>
        ) : null}
      </header>

      {run.error ? (
        <Alert
          title="This run failed"
          action={
            <Button variant="secondary" onClick={onRetryRun}>
              Retry
            </Button>
          }
        >
          {run.error}
        </Alert>
      ) : null}

      <div
        className="flex gap-1 rounded-lg border border-border-strong bg-surface-2 p-1 md:hidden"
        role="tablist"
        aria-label="Answers"
        onKeyDown={(event) => {
          if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
          event.preventDefault();
          const next = tab === "naive" ? "lightrag" : "naive";
          setTab(next);
          const tabId = next === "naive" ? "tab-naive" : "tab-light";
          requestAnimationFrame(() => document.getElementById(tabId)?.focus());
        }}
      >
        <TabButton id="tab-naive" controls={`${naiveId}-panel`} selected={tab === "naive"} onSelect={() => setTab("naive")}>
          NaiveRAG
        </TabButton>
        <TabButton id="tab-light" controls={`${lightId}-panel`} selected={tab === "lightrag"} onSelect={() => setTab("lightrag")}>
          LightRAG
        </TabButton>
      </div>

      <div className="grid items-start gap-4 md:grid-cols-2">
        <div className={tab === "naive" ? "min-w-0" : "hidden min-w-0 md:block"}>
          <AnswerColumn
            ragType="naiverag"
            panelId={`${naiveId}-panel`}
            badgeId={naiveId}
            result={run.naive}
            suppressError={Boolean(run.error)}
            retryLabel={run.action === "compare" ? "Retry NaiveRAG" : "Retry evaluation"}
            onRetry={() => (run.action === "compare" ? onRetryColumn("naive") : onRetryRun())}
          />
        </div>
        <div className={tab === "lightrag" ? "min-w-0" : "hidden min-w-0 md:block"}>
          <AnswerColumn
            ragType="lightrag"
            mode={run.mode}
            panelId={`${lightId}-panel`}
            badgeId={lightId}
            result={run.lightrag}
            suppressError={Boolean(run.error)}
            retryLabel={run.action === "compare" ? "Retry LightRAG" : "Retry evaluation"}
            onRetry={() => (run.action === "compare" ? onRetryColumn("lightrag") : onRetryRun())}
          />
        </div>
      </div>
    </article>
  );
}

function TabButton({
  id,
  controls,
  selected,
  onSelect,
  children,
}: {
  id: string;
  controls: string;
  selected: boolean;
  onSelect: () => void;
  children: string;
}) {
  return (
    <button
      id={id}
      type="button"
      role="tab"
      aria-selected={selected}
      aria-controls={controls}
      tabIndex={selected ? 0 : -1}
      onClick={onSelect}
      className={selected ? "min-h-10 flex-1 rounded-md bg-bg text-sm font-medium text-text" : "min-h-10 flex-1 rounded-md text-sm font-medium text-text-muted"}
    >
      {children}
    </button>
  );
}
