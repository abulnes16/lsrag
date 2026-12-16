import type { ReactNode } from "react";
import { cn } from "@/shared/cn";

interface AlertProps {
  tone?: "error" | "info";
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}

export function Alert({ tone = "error", title, children, action }: AlertProps) {
  const error = tone === "error";
  return (
    <div
      role={error ? "alert" : "status"}
      className={cn(
        "rounded-lg border px-4 py-3",
        error ? "border-danger bg-danger-bg text-danger" : "border-border bg-surface-2 text-text",
      )}
    >
      <p className="font-medium">{title}</p>
      {children ? <div className={cn("mt-1 text-sm", error ? "text-danger" : "text-text-muted")}>{children}</div> : null}
      {action ? <div className="mt-3">{action}</div> : null}
    </div>
  );
}
