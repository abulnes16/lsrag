import { cn } from "@/shared/cn";
import { systemLabel } from "@/shared/rag";
import type { RagType } from "@/models";

interface SystemBadgeProps {
  ragType: RagType;
  mode?: string;
  id?: string;
}

export function SystemBadge({ ragType, mode, id }: SystemBadgeProps) {
  const naive = ragType === "naiverag";
  return (
    <span id={id} className={cn("inline-flex items-center gap-2 text-sm font-semibold", naive ? "text-naive" : "text-light")}>
      <span aria-hidden className={cn("size-2 shrink-0 rounded-full", naive ? "bg-naive" : "bg-light")} />
      {systemLabel(ragType, mode)}
    </span>
  );
}
