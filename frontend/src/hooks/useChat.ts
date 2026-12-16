import { useRef, useState } from "react";
import { createId } from "@/shared/id";
import type { ChatMessage, LightRagMode, RagType } from "@/models";
import { api, toErrorMessage } from "@/services/api";

const DEFAULT_MODE: LightRagMode = "mix";

export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [ragType, setRagType] = useState<RagType>("lightrag");
  const [mode, setMode] = useState<LightRagMode>(DEFAULT_MODE);
  const [loading, setLoading] = useState(false);
  const inFlight = useRef(false);

  const send = async (raw?: string) => {
    const query = (raw ?? input).trim();
    if (!query || inFlight.current) return;

    const ragTypeNow = ragType;
    const modeNow = mode;
    if (raw === undefined) setInput("");

    inFlight.current = true;
    setMessages((prev) => [...prev, { id: createId(), role: "user", text: query }]);
    setLoading(true);

    try {
      const result = await api.chat(query, ragTypeNow, ragTypeNow === "lightrag" ? modeNow : undefined);
      setMessages((prev) => [
        ...prev,
        {
          id: createId(),
          role: "assistant",
          text: result.response ?? "",
          ragType: ragTypeNow,
          mode: ragTypeNow === "lightrag" ? modeNow : undefined,
          contexts: result.contexts,
        },
      ]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: createId(),
          role: "error",
          text: toErrorMessage(error),
          retry: { query, ragType: ragTypeNow, mode: modeNow },
        },
      ]);
    } finally {
      inFlight.current = false;
      setLoading(false);
    }
  };

  const retry = async (messageId: string) => {
    const failed = messages.find((message) => message.id === messageId && message.role === "error");
    if (!failed?.retry || inFlight.current) return;

    const { query, ragType: retryType, mode: retryMode } = failed.retry;
    inFlight.current = true;
    setMessages((prev) => prev.filter((message) => message.id !== messageId));
    setLoading(true);

    try {
      const result = await api.chat(query, retryType, retryType === "lightrag" ? retryMode : undefined);
      setMessages((prev) => [
        ...prev,
        {
          id: createId(),
          role: "assistant",
          text: result.response ?? "",
          ragType: retryType,
          mode: retryType === "lightrag" ? retryMode : undefined,
          contexts: result.contexts,
        },
      ]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: createId(),
          role: "error",
          text: toErrorMessage(error),
          retry: failed.retry,
        },
      ]);
    } finally {
      inFlight.current = false;
      setLoading(false);
    }
  };

  const clear = () => {
    if (inFlight.current) return;
    setMessages([]);
  };

  return {
    messages,
    input,
    setInput,
    ragType,
    setRagType,
    mode,
    setMode,
    loading,
    send,
    retry,
    clear,
  };
}
