"use client";

import ExperimentControls from "@/components/experiment/ExperimentControls";
import MetricsTable from "@/components/experiment/MetricsTable";
import { RunHistory } from "@/components/experiment/RunHistory";
import { RunView } from "@/components/experiment/RunView";
import { formatRunMarkdown } from "@/shared/runMarkdown";
import { useExperiment } from "@/hooks/useExperiment";

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export default function ExperimentWorkspace() {
  const {
    query,
    setQuery,
    reference,
    setReference,
    mode,
    setMode,
    action,
    setAction,
    runs,
    selected,
    selectRun,
    pending,
    liveMessage,
    run,
    retryRun,
    retryColumn,
    clearHistory,
  } = useExperiment();

  return (
    <div className="flex flex-col gap-6">
      <p className="sr-only" role="status" aria-live="polite">
        {liveMessage}
      </p>
      <div>
        <h1 className="text-2xl font-semibold text-text">Experiment</h1>
        <p className="mt-1 max-w-3xl text-sm text-text-muted">
          Compare one NaiveRAG answer with one LightRAG answer. Each run keeps the question, reference, and mode that produced it.
        </p>
      </div>

      <ExperimentControls
        query={query}
        reference={reference}
        mode={mode}
        action={action}
        pending={pending}
        onQueryChange={setQuery}
        onReferenceChange={setReference}
        onModeChange={setMode}
        onActionChange={setAction}
        onSubmit={run}
      />

      {selected ? (
        <RunView
          key={selected.id}
          run={selected}
          onRetryRun={() => retryRun(selected.id)}
          onRetryColumn={(column) => void retryColumn(selected.id, column)}
          onCopy={() => copyText(formatRunMarkdown(selected))}
        />
      ) : (
        <section className="rounded-xl border border-border bg-surface px-6 py-14 text-center">
          <h2 className="text-lg font-semibold text-text">No runs yet</h2>
          <p className="mx-auto mt-2 max-w-xl text-sm text-text-muted">
            Enter a question and run a comparison. The question stays in the form so you can edit it and run it again.
          </p>
        </section>
      )}

      <MetricsTable run={selected} onRetry={() => selected && retryRun(selected.id)} />
      <RunHistory
        runs={runs}
        selectedId={selected?.id ?? null}
        pending={pending}
        onSelect={selectRun}
        onClear={clearHistory}
      />
    </div>
  );
}
