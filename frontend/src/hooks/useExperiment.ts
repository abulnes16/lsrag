import { useRef, useState } from "react";
import { createId } from "@/shared/id";
import { timed, type Timed } from "@/shared/timed";
import type { ColumnResult, ExperimentRun, LightRagMode, QueryResponse, RunAction } from "@/models";
import { api, toErrorMessage } from "@/services/api";

function columnFromAnswer(text: string | undefined, contexts: string[] | undefined, emptyError: string, roundTripMs?: number): ColumnResult {
  if (!text || !text.trim()) {
    return { status: "error", text: "", error: emptyError, contexts, roundTripMs };
  }
  return { status: "ok", text, contexts, roundTripMs };
}

function columnFromTimed(result: Timed<QueryResponse>, label: string): ColumnResult {
  if (!result.ok) {
    return { status: "error", text: "", error: result.error, roundTripMs: result.ms };
  }
  return columnFromAnswer(result.value.response, result.value.contexts, `${label} returned an empty answer.`, result.ms);
}

export function useExperiment() {
  const [query, setQuery] = useState("");
  const [reference, setReference] = useState("");
  const [mode, setMode] = useState<LightRagMode>("mix");
  const [action, setAction] = useState<RunAction>("compare");
  const [runs, setRuns] = useState<ExperimentRun[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [liveMessage, setLiveMessage] = useState("");
  const inFlight = useRef(false);
  const nextNumber = useRef(1);

  const patch = (id: string, updater: (run: ExperimentRun) => ExperimentRun) => {
    setRuns((prev) => prev.map((run) => (run.id === id ? updater(run) : run)));
  };

  const placePending = (spec: Pick<ExperimentRun, "id" | "number" | "query" | "reference" | "mode" | "action">, insert: boolean) => {
    const pendingRun: ExperimentRun = {
      ...spec,
      naive: { status: "pending", text: "" },
      lightrag: { status: "pending", text: "" },
      metrics: null,
    };
    setRuns((prev) => (insert ? [pendingRun, ...prev] : prev.map((run) => (run.id === spec.id ? pendingRun : run))));
    setSelectedId(spec.id);
  };

  const execute = async (spec: Pick<ExperimentRun, "id" | "number" | "query" | "reference" | "mode" | "action">, insert: boolean) => {
    if (inFlight.current) return;
    inFlight.current = true;
    setPending(true);
    setLiveMessage("");
    placePending(spec, insert);

    try {
      if (spec.action === "compare") {
        const [naiveColumn, lightColumn] = await Promise.all([
          timed(() => api.chat(spec.query, "naiverag")).then((result) => {
            const column = columnFromTimed(result, "NaiveRAG");
            patch(spec.id, (run) => ({ ...run, naive: column }));
            return column;
          }),
          timed(() => api.chat(spec.query, "lightrag", spec.mode)).then((result) => {
            const column = columnFromTimed(result, "LightRAG");
            patch(spec.id, (run) => ({ ...run, lightrag: column }));
            return column;
          }),
        ]);

        if (naiveColumn.status === "error" && lightColumn.status === "error") {
          setLiveMessage("Both systems failed.");
        } else if (naiveColumn.status === "error" || lightColumn.status === "error") {
          setLiveMessage("Comparison finished with an error in one system.");
        } else {
          setLiveMessage("Comparison ready.");
        }
        return;
      }

      const started = performance.now();
      try {
        const result = await api.evaluate(spec.query, spec.reference, spec.mode);
        const ms = performance.now() - started;
        patch(spec.id, (run) => ({
          ...run,
          evaluationRoundTripMs: ms,
          naive: columnFromAnswer(result.naive?.response, result.naive?.contexts, "NaiveRAG returned an empty answer."),
          lightrag: columnFromAnswer(result.lightrag?.response, result.lightrag?.contexts, "LightRAG returned an empty answer."),
          metrics: {
            naive: result.naive?.metrics ?? {},
            lightrag: result.lightrag?.metrics ?? {},
          },
        }));
        setLiveMessage("Evaluation ready.");
      } catch (error) {
        const message = toErrorMessage(error);
        patch(spec.id, (run) => ({
          ...run,
          evaluationRoundTripMs: performance.now() - started,
          error: message,
          naive: { status: "error", text: "", error: message },
          lightrag: { status: "error", text: "", error: message },
          metrics: null,
        }));
        setLiveMessage("");
      }
    } finally {
      inFlight.current = false;
      setPending(false);
    }
  };

  const run = () => {
    const currentQuery = query.trim();
    const currentReference = reference.trim();
    if (!currentQuery || inFlight.current) return;
    if (action === "evaluate" && !currentReference) return;

    void execute(
      {
        id: createId(),
        number: nextNumber.current++,
        query: currentQuery,
        reference: currentReference,
        mode,
        action,
      },
      true,
    );
  };

  const retryRun = (id: string) => {
    const runRecord = runs.find((item) => item.id === id);
    if (!runRecord || inFlight.current) return;
    void execute(
      {
        id: runRecord.id,
        number: runRecord.number,
        query: runRecord.query,
        reference: runRecord.reference,
        mode: runRecord.mode,
        action: runRecord.action,
      },
      false,
    );
  };

  const retryColumn = async (id: string, column: "naive" | "lightrag") => {
    const runRecord = runs.find((item) => item.id === id);
    if (!runRecord || inFlight.current) return;
    if (runRecord.action !== "compare") {
      retryRun(id);
      return;
    }

    inFlight.current = true;
    setPending(true);
    setLiveMessage("");
    patch(id, (run) => ({ ...run, [column]: { status: "pending", text: "" } }));

    try {
      const result = await timed(() =>
        api.chat(
          runRecord.query,
          column === "naive" ? "naiverag" : "lightrag",
          column === "lightrag" ? runRecord.mode : undefined,
        ),
      );
      const next = columnFromTimed(result, column === "naive" ? "NaiveRAG" : "LightRAG");
      patch(id, (run) => ({ ...run, [column]: next }));
      setLiveMessage(next.status === "error" ? "" : "Retry finished.");
    } finally {
      inFlight.current = false;
      setPending(false);
    }
  };

  const clearHistory = () => {
    if (inFlight.current) return;
    setRuns([]);
    setSelectedId(null);
    nextNumber.current = 1;
    setLiveMessage("Run history cleared.");
  };

  const selected = runs.find((item) => item.id === selectedId) ?? null;

  return {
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
    selectRun: setSelectedId,
    pending,
    liveMessage,
    run,
    retryRun,
    retryColumn,
    clearHistory,
  };
}
