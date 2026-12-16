"use client";

import { useEffect, useRef, type FormEvent } from "react";
import { AnswerBody } from "@/components/chat/AnswerBody";
import { Alert } from "@/components/ui/Alert";
import { Button } from "@/components/ui/Button";
import { SegmentedControl } from "@/components/ui/SegmentedControl";
import { Select } from "@/components/ui/Select";
import { Skeleton } from "@/components/ui/Skeleton";
import { SystemBadge } from "@/components/ui/SystemBadge";
import { useChat } from "@/hooks/useChat";
import { isLightRagMode, LIGHT_RAG_MODES, systemLabel } from "@/shared/rag";
import type { RagType } from "@/models";

const EXAMPLES = [
  "Why did Stalin want control of Eastern Europe?",
  "When did the Cold War end?",
  "What was the Marshall Plan?",
];

export default function ChatModule() {
  const { messages, input, setInput, ragType, setRagType, mode, setMode, loading, send, retry, clear } = useChat();
  const endRef = useRef<HTMLDivElement>(null);
  const modeInfo = LIGHT_RAG_MODES.find((item) => item.value === mode);

  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    endRef.current?.scrollIntoView({ block: "end", behavior: reduce ? "auto" : "smooth" });
  }, [messages, loading]);

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    void send();
  };

  return (
    <section className="mx-auto flex min-h-0 w-full max-w-[880px] flex-1 flex-col">
      <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold text-text">Chat</h1>
          <p className="mt-1 max-w-xl text-sm text-text-muted">
            Ask the indexed knowledge base. Each answer is labeled with the system that wrote it.
          </p>
        </div>
        <Button variant="ghost" onClick={clear} disabled={messages.length === 0 || loading}>
          Clear chat
        </Button>
      </div>

      <div className="mb-4 flex flex-col gap-4 sm:flex-row sm:flex-wrap sm:items-end">
        <SegmentedControl<RagType>
          label="RAG system"
          value={ragType}
          onChange={setRagType}
          options={[
            { value: "lightrag", label: "LightRAG" },
            { value: "naiverag", label: "NaiveRAG" },
          ]}
        />
        {ragType === "lightrag" ? (
          <Select
            id="chat-lightrag-mode"
            className="w-full sm:w-64"
            label="LightRAG mode"
            hint={modeInfo?.description}
            value={mode}
            onChange={(value) => {
              if (isLightRagMode(value)) setMode(value);
            }}
            options={LIGHT_RAG_MODES.map((item) => ({ value: item.value, label: item.label }))}
          />
        ) : (
          <p className="pb-2 text-sm text-text-muted">NaiveRAG does not use a LightRAG mode.</p>
        )}
      </div>

      <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border border-border bg-surface">
        <div
          role="log"
          aria-live="polite"
          aria-relevant="additions"
          aria-label="Conversation"
          className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4"
        >
          {messages.length === 0 && !loading ? (
            <div className="m-auto w-full max-w-lg py-8 text-center">
              <p className="text-base text-text">Ask a question about the indexed knowledge base.</p>
              <p className="mt-1 text-sm text-text-muted">
                Answers use {systemLabel(ragType, ragType === "lightrag" ? mode : undefined)}.
              </p>
              <ul className="mt-4 flex flex-col gap-2">
                {EXAMPLES.map((example) => (
                  <li key={example}>
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => void send(example)}
                      className="w-full rounded-lg border border-border-strong px-3 py-2 text-left text-sm text-text hover:bg-surface-2 disabled:opacity-50"
                    >
                      {example}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          {messages.map((message) => {
            if (message.role === "user") {
              return (
                <div key={message.id} className="flex justify-end">
                  <div className="max-w-[80%] whitespace-pre-wrap break-words rounded-lg bg-user px-4 py-2 text-[15px] leading-relaxed text-white">
                    <span className="sr-only">You: </span>
                    {message.text}
                  </div>
                </div>
              );
            }

            if (message.role === "error") {
              return (
                <Alert
                  key={message.id}
                  title="Could not get an answer"
                  action={
                    <Button variant="secondary" onClick={() => void retry(message.id)} disabled={loading}>
                      Retry
                    </Button>
                  }
                >
                  {message.text}
                </Alert>
              );
            }

            return (
              <article key={message.id} className="rounded-lg border border-border bg-surface-2 px-4 py-3">
                {message.ragType ? <SystemBadge ragType={message.ragType} mode={message.mode} /> : null}
                <div className="mt-3">
                  <AnswerBody text={message.text} contexts={message.contexts} />
                </div>
              </article>
            );
          })}

          {loading ? (
            <div role="status" className="rounded-lg border border-border bg-surface-2 px-4 py-3">
              <p className="text-sm text-text-muted">Generating answer…</p>
              <div className="mt-3 space-y-2">
                <Skeleton className="h-4 w-11/12" />
                <Skeleton className="h-4 w-10/12" />
                <Skeleton className="h-4 w-7/12" />
              </div>
            </div>
          ) : null}
          <div ref={endRef} />
        </div>

        <form onSubmit={onSubmit} className="border-t border-border bg-surface-2 p-3">
          <label htmlFor="chat-question" className="mb-1 block text-sm font-medium text-text">
            Question
          </label>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              id="chat-question"
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Ask about the knowledge base…"
              autoComplete="off"
              className="h-10 min-w-0 flex-1 rounded-lg border border-border-strong bg-bg px-3 text-sm text-text placeholder:text-text-muted"
            />
            <Button type="submit" disabled={loading || !input.trim()} loading={loading} className="sm:shrink-0">
              {loading ? "Sending…" : "Send"}
            </Button>
          </div>
        </form>
      </div>
    </section>
  );
}
