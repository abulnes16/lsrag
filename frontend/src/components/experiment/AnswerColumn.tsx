"use client";

import { AnswerBody } from "@/components/chat/AnswerBody";
import { Alert } from "@/components/ui/Alert";
import { Button } from "@/components/ui/Button";
import { Panel } from "@/components/ui/Panel";
import { Skeleton } from "@/components/ui/Skeleton";
import { SystemBadge } from "@/components/ui/SystemBadge";
import { formatDuration } from "@/shared/format";
import type { ColumnResult, RagType } from "@/models";

interface AnswerColumnProps {
  ragType: RagType;
  mode?: string;
  panelId: string;
  badgeId: string;
  result: ColumnResult;
  suppressError: boolean;
  retryLabel: string;
  onRetry: () => void;
}

export function AnswerColumn({ ragType, mode, panelId, badgeId, result, suppressError, retryLabel, onRetry }: AnswerColumnProps) {
  const label = ragType === "naiverag" ? "NaiveRAG" : "LightRAG";

  return (
    <Panel
      id={panelId}
      labelledBy={badgeId}
      className="flex flex-col md:max-h-[32rem]"
      header={
        <div className="flex items-start justify-between gap-3">
          <SystemBadge id={badgeId} ragType={ragType} mode={mode} />
          {result.roundTripMs != null && result.status !== "pending" ? (
            <p className="text-right text-xs text-text-muted">
              <span className="font-mono text-sm text-text">{formatDuration(result.roundTripMs)}</span>
              <span className="mt-0.5 block">Client-measured round-trip</span>
            </p>
          ) : null}
        </div>
      }
    >
      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {result.status === "pending" ? (
          <div role="status" className="space-y-3">
            <p className="text-sm text-text-muted">Generating {label} answer…</p>
            <Skeleton className="h-4 w-11/12" />
            <Skeleton className="h-4 w-10/12" />
            <Skeleton className="h-4 w-8/12" />
          </div>
        ) : null}

        {result.status === "error" && !suppressError ? (
          <Alert
            title={`${label} could not answer`}
            action={
              <Button variant="secondary" onClick={onRetry}>
                {retryLabel}
              </Button>
            }
          >
            {result.error}
          </Alert>
        ) : null}

        {result.status === "error" && suppressError ? (
          <p className="text-sm text-text-muted">No answer was returned.</p>
        ) : null}

        {result.status === "ok" ? <AnswerBody text={result.text} contexts={result.contexts} /> : null}
      </div>
    </Panel>
  );
}
