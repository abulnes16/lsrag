import { useId, useRef } from "react";
import { cn } from "@/shared/cn";

interface SegmentOption<T extends string> {
  value: T;
  label: string;
  disabled?: boolean;
}

interface SegmentedControlProps<T extends string> {
  label: string;
  value: T;
  onChange: (value: T) => void;
  options: SegmentOption<T>[];
  hint?: string;
  hintId?: string;
}

export function SegmentedControl<T extends string>({
  label,
  value,
  onChange,
  options,
  hint,
  hintId,
}: SegmentedControlProps<T>) {
  const groupId = useId();
  const generatedHintId = `${groupId}-hint`;
  const descriptionId = hint ? hintId ?? generatedHintId : undefined;
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});

  const move = (direction: 1 | -1) => {
    const enabled = options.filter((option) => !option.disabled);
    if (enabled.length === 0) return;
    const current = Math.max(0, enabled.findIndex((option) => option.value === value));
    const next = enabled[(current + direction + enabled.length) % enabled.length];
    onChange(next.value);
    requestAnimationFrame(() => refs.current[next.value]?.focus());
  };

  return (
    <div>
      <div id={groupId} className="mb-1 text-sm font-medium text-text">
        {label}
      </div>
      <div
        role="radiogroup"
        aria-labelledby={groupId}
        aria-describedby={descriptionId}
        className="inline-flex flex-wrap gap-1 rounded-lg border border-border-strong bg-surface-2 p-1"
      >
        {options.map((option) => {
          const selected = option.value === value;
          return (
            <button
              key={option.value}
              ref={(node) => {
                refs.current[option.value] = node;
              }}
              type="button"
              role="radio"
              aria-checked={selected}
              disabled={option.disabled}
              tabIndex={selected ? 0 : -1}
              onClick={() => onChange(option.value)}
              onKeyDown={(event) => {
                if (event.key === "ArrowRight" || event.key === "ArrowDown") {
                  event.preventDefault();
                  move(1);
                } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
                  event.preventDefault();
                  move(-1);
                }
              }}
              className={cn(
                "min-h-9 rounded-md px-3 py-1.5 text-sm font-medium",
                selected ? "bg-bg text-text" : "text-text-muted hover:text-text",
              )}
            >
              {option.label}
            </button>
          );
        })}
      </div>
      {hint ? (
        <p id={descriptionId} className="mt-1 max-w-xl text-sm text-text-muted">
          {hint}
        </p>
      ) : null}
    </div>
  );
}
