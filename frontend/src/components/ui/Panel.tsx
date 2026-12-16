import type { ReactNode } from "react";
import { cn } from "@/shared/cn";

interface PanelProps {
  id?: string;
  header?: ReactNode;
  children: ReactNode;
  className?: string;
  labelledBy?: string;
}

export function Panel({ id, header, children, className, labelledBy }: PanelProps) {
  return (
    <section id={id} aria-labelledby={labelledBy} className={cn("rounded-xl border border-border bg-surface", className)}>
      {header ? <div className="border-b border-border bg-surface-2 px-4 py-3">{header}</div> : null}
      {children}
    </section>
  );
}
