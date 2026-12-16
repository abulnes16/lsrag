"use client";

import { useState } from "react";
import { Markdown } from "@/components/ui/Markdown";
import { RetrievedChunks } from "@/components/chat/RetrievedChunks";

const COLLAPSE_AT = 1500;

export function AnswerBody({ text, contexts }: { text: string; contexts?: string[] }) {
  const long = text.length > COLLAPSE_AT;
  const [expanded, setExpanded] = useState(true);

  return (
    <div>
      <div className={long && !expanded ? "relative max-h-48 overflow-hidden" : undefined}>
        <Markdown text={text} />
      </div>
      {long ? (
        <button type="button" className="mt-2 text-sm font-medium text-focus underline" onClick={() => setExpanded((value) => !value)}>
          {expanded ? "Collapse" : "Expand answer"}
        </button>
      ) : null}
      <RetrievedChunks contexts={contexts} />
    </div>
  );
}
