import { useEffect, useRef, type TextareaHTMLAttributes } from "react";
import { cn } from "@/shared/cn";

interface TextAreaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  id: string;
  label: string;
  hint?: string;
  error?: string;
}

export function TextArea({ id, label, hint, error, className, value, ...props }: TextAreaProps) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const hintId = hint ? `${id}-hint` : undefined;
  const errorId = error ? `${id}-error` : undefined;
  const describedBy = [hintId, errorId].filter(Boolean).join(" ") || undefined;

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 240)}px`;
  }, [value]);

  return (
    <div className={className}>
      <label htmlFor={id} className="mb-1 block text-sm font-medium text-text">
        {label}
      </label>
      <textarea
        {...props}
        id={id}
        ref={ref}
        value={value}
        rows={props.rows ?? 2}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={cn(
          "min-h-20 w-full resize-y rounded-lg border border-border-strong bg-surface-2 px-3 py-2 text-sm leading-relaxed text-text placeholder:text-text-muted",
          className,
        )}
      />
      {hint ? (
        <p id={hintId} className="mt-1 text-sm text-text-muted">
          {hint}
        </p>
      ) : null}
      {error ? (
        <p id={errorId} className="mt-1 text-sm text-danger">
          {error}
        </p>
      ) : null}
    </div>
  );
}
