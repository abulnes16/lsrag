import type { EvaluateRequest, EvaluateResponse, QueryRequest, QueryResponse } from "@/models";

export class ApiError extends Error {
  readonly status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function toErrorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error && error.message) return error.message;
  return "Could not reach the backend. Check that the API is running on port 8000.";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/**
 * The backend sometimes returns retrieved chunks internally but does not
 * send them. Only a real string array is forwarded to the UI.
 */
export function normalizeContexts(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined;
  const contexts = value.filter((item): item is string => typeof item === "string" && item.trim().length > 0);
  return contexts.length > 0 ? contexts : undefined;
}

const UNREACHABLE = "Could not reach the backend. Check that the API is running on port 8000.";

class ApiClient {
  private baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl;
  }

  private async post<T>(endpoint: string, data: object): Promise<T> {
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
    } catch {
      throw new ApiError(UNREACHABLE);
    }

    let body: unknown;
    try {
      body = await response.json();
    } catch {
      throw new ApiError(
        response.ok
          ? "The backend returned a response that could not be read."
          : `The backend returned ${response.status} ${response.statusText}.`,
        response.status,
      );
    }

    const record = isRecord(body) ? body : null;
    const errorText = record && typeof record.error === "string" && record.error.trim() ? record.error : undefined;
    const hasPayload = Boolean(record && ("response" in record || "naive" in record || "lightrag" in record));

    if (!response.ok) {
      throw new ApiError(errorText || `API error on ${endpoint}: ${response.statusText}`, response.status);
    }

    // The API reports failures as HTTP 200 with {"error": "..."}.
    if (errorText && !hasPayload) {
      throw new ApiError(errorText, response.status);
    }

    return body as T;
  }

  public async chat(query: string, ragType?: string, lightragMode?: string): Promise<QueryResponse> {
    const payload: QueryRequest = { query };
    if (ragType) payload.rag_type = ragType;
    if (lightragMode) payload.lightrag_mode = lightragMode;

    const data = await this.post<QueryResponse>("/chat", payload);
    if (typeof data.response !== "string" || data.response.length === 0) {
      throw new ApiError(data.error || "The backend returned an empty answer.");
    }

    return {
      response: data.response,
      contexts: normalizeContexts(data.contexts),
    };
  }

  public async evaluate(query: string, reference: string, lightragMode?: string): Promise<EvaluateResponse> {
    const payload: EvaluateRequest = { query, reference };
    if (lightragMode) payload.lightrag_mode = lightragMode;

    const data = await this.post<EvaluateResponse>("/evaluate", payload);
    if (!data.naive || !data.lightrag) {
      throw new ApiError(data.error || "The backend returned an incomplete evaluation.");
    }

    return {
      naive: {
        response: data.naive.response ?? "",
        metrics: data.naive.metrics ?? {},
        contexts: normalizeContexts(data.naive.contexts),
      },
      lightrag: {
        response: data.lightrag.response ?? "",
        metrics: data.lightrag.metrics ?? {},
        contexts: normalizeContexts(data.lightrag.contexts),
      },
    };
  }
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
export const api = new ApiClient(API_URL);
