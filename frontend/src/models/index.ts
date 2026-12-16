export interface Message {
  role: "user" | "bot";
  text: string;
}

export type RagType = "lightrag" | "naiverag";

export type LightRagMode = "mix" | "hybrid" | "local" | "global";

export type RunAction = "compare" | "evaluate";

export interface QueryRequest {
  query: string;
  rag_type?: string;
  lightrag_mode?: string;
}

export interface EvaluateRequest {
  query: string;
  reference: string;
  lightrag_mode?: string;
}

export interface MetricDetail {
  _value?: number | null;
  value?: number | null;
  reason?: string | null;
  error?: string;
}

export interface ServiceMetrics {
  faithfulness?: MetricDetail | number | null;
  recall?: MetricDetail | number | null;
  relevancy?: MetricDetail | number | null;
  ndcg?: MetricDetail | number | null;
}

export interface EvaluationMetrics {
  naive?: ServiceMetrics;
  lightrag?: ServiceMetrics;
}

/**
 * `contexts` is not returned by /chat today. The UI renders retrieved
 * chunks only when a response includes this array.
 */
export interface QueryResponse {
  response: string;
  error?: string;
  contexts?: string[];
}

/**
 * `contexts` on each system is not returned by /evaluate today.
 * A top-level `error` is how the backend reports failure with HTTP 200.
 */
export interface EvaluateResponse {
  error?: string;
  naive?: {
    response?: string;
    metrics?: ServiceMetrics;
    contexts?: string[];
  };
  lightrag?: {
    response?: string;
    metrics?: ServiceMetrics;
    contexts?: string[];
  };
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "error";
  text: string;
  ragType?: RagType;
  mode?: LightRagMode;
  contexts?: string[];
  retry?: {
    query: string;
    ragType: RagType;
    mode: LightRagMode;
  };
}

export interface ColumnResult {
  status: "pending" | "ok" | "error";
  text: string;
  error?: string;
  /** Browser round-trip for one /chat call. Not set for /evaluate. */
  roundTripMs?: number;
  contexts?: string[];
}

export interface ExperimentRun {
  id: string;
  number: number;
  query: string;
  reference: string;
  mode: LightRagMode;
  action: RunAction;
  naive: ColumnResult;
  lightrag: ColumnResult;
  metrics: EvaluationMetrics | null;
  /** Set when the whole /evaluate request fails. */
  error?: string;
  /** Combined /evaluate browser round-trip. Not model latency. */
  evaluationRoundTripMs?: number;
}
