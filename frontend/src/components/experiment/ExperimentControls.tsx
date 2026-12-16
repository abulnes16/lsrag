"use client";

import { useEffect, useState, type FormEvent } from "react";
import { Button } from "@/components/ui/Button";
import { SegmentedControl } from "@/components/ui/SegmentedControl";
import { Select } from "@/components/ui/Select";
import { TextArea } from "@/components/ui/TextArea";
import { TextField } from "@/components/ui/TextField";
import { isLightRagMode, LIGHT_RAG_MODES } from "@/shared/rag";
import type { LightRagMode, RunAction } from "@/models";

interface ExperimentControlsProps {
  query: string;
  reference: string;
  mode: LightRagMode;
  action: RunAction;
  pending: boolean;
  onQueryChange: (value: string) => void;
  onReferenceChange: (value: string) => void;
  onModeChange: (value: LightRagMode) => void;
  onActionChange: (value: RunAction) => void;
  onSubmit: () => void;
}

export default function ExperimentControls({
  query,
  reference,
  mode,
  action,
  pending,
  onQueryChange,
  onReferenceChange,
  onModeChange,
  onActionChange,
  onSubmit,
}: ExperimentControlsProps) {
  const [referenceError, setReferenceError] = useState(false);
  const modeInfo = LIGHT_RAG_MODES.find((item) => item.value === mode);
  const actionHint =
    action === "evaluate"
      ? "Scores both answers against the reference. Higher is better for every metric."
      : "Asks NaiveRAG and LightRAG and does not compute metrics.";

  useEffect(() => {
    if (referenceError) {
      document.getElementById("experiment-reference")?.focus();
    }
  }, [referenceError]);

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (pending || !query.trim()) return;
    if (action === "evaluate" && !reference.trim()) {
      setReferenceError(true);
      return;
    }
    setReferenceError(false);
    onSubmit();
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-4 rounded-xl border border-border bg-surface p-4 md:p-6">
      <TextField
        id="experiment-question"
        label="Question"
        hint="Press Enter to run the selected action."
        value={query}
        onChange={(event) => onQueryChange(event.target.value)}
        placeholder="Ask something the knowledge base can answer"
        autoComplete="off"
      />
      <TextArea
        id="experiment-reference"
        label="Reference"
        hint="Optional. Required only for Compare + evaluate. Enter adds a new line."
        error={referenceError ? "Add a reference to evaluate metrics." : undefined}
        value={reference}
        onChange={(event) => {
          onReferenceChange(event.target.value);
          if (event.target.value.trim()) setReferenceError(false);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
            event.preventDefault();
            event.currentTarget.form?.requestSubmit();
          }
        }}
        placeholder="Golden answer used only when you evaluate metrics"
        autoComplete="off"
      />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,16rem)_1fr] lg:items-start">
        <Select
          id="experiment-mode"
          label="LightRAG mode"
          hint={modeInfo?.description}
          value={mode}
          onChange={(value) => {
            if (isLightRagMode(value)) onModeChange(value);
          }}
          options={LIGHT_RAG_MODES.map((item) => ({ value: item.value, label: item.label }))}
        />
        <SegmentedControl<RunAction>
          label="What this run does"
          value={action}
          onChange={onActionChange}
          hint={actionHint}
          hintId="experiment-action-hint"
          options={[
            { value: "compare", label: "Compare answers" },
            { value: "evaluate", label: "Compare + evaluate" },
          ]}
        />
      </div>
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-end">
        <Button
          type="submit"
          loading={pending}
          disabled={pending || !query.trim()}
          aria-describedby="experiment-action-hint"
          className="w-full sm:w-auto"
        >
          {pending ? "Running comparison…" : "Run comparison"}
        </Button>
      </div>
    </form>
  );
}
