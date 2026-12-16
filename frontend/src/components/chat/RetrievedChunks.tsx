"use client";

import { useState } from "react";

/**
 * Extension point for retrieved chunks.
 * /chat and /evaluate do not return `contexts` today, so this renders
 * nothing until the API includes a non-empty string array. No placeholder
 * data is invented.
 */
export function RetrievedChunks({ contexts }: { contexts?: string[] }) {
  if (!contexts || contexts.length === 0) return null;

  return (
    <details className="mt-4 rounded-lg border border-border bg-bg px-3 py-2">
      <summary className="cursor-pointer text-sm font-medium text-text">Retrieved chunks ({contexts.length})</summary>
      <ol className="mt-3 list-decimal space-y-3 pl-5 text-sm leading-relaxed text-text-muted">
        {contexts.map((chunk, index) => (
          <li key={`${index}-${chunk.slice(0, 24)}`}>
            <ChunkText text={chunk} />
          </li>
        ))}
      </ol>
    </details>
  );
}

function ChunkText({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  const long = text.length > 280;

  return (
    <div>
      <p className={open ? "whitespace-pre-wrap text-text" : "line-clamp-3 whitespace-pre-wrap text-text"}>{text}</p>
      {long ? (
        <button type="button" className="mt-1 text-sm text-focus underline" onClick={() => setOpen((value) => !value)}>
          {open ? "Show less" : "Show more"}
        </button>
      ) : null}
    </div>
  );
}
