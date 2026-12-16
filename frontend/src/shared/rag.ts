import type { LightRagMode, RagType } from "@/models";

export const LIGHT_RAG_MODES: { value: LightRagMode; label: string; description: string }[] = [
  {
    value: "mix",
    label: "Mix",
    description: "Combines the knowledge graph with vector search.",
  },
  {
    value: "hybrid",
    label: "Hybrid",
    description: "Uses both local entities and global relationships.",
  },
  {
    value: "local",
    label: "Local",
    description: "Retrieves from entities and their nearby context.",
  },
  {
    value: "global",
    label: "Global",
    description: "Retrieves from high-level relationship summaries.",
  },
];

export function isLightRagMode(value: string): value is LightRagMode {
  return LIGHT_RAG_MODES.some((mode) => mode.value === value);
}

export function modeLabel(mode: string | undefined): string {
  const known = LIGHT_RAG_MODES.find((item) => item.value === mode);
  if (known) return known.label;
  if (!mode) return "Mix";
  return mode.charAt(0).toUpperCase() + mode.slice(1);
}

export function systemLabel(ragType: RagType, mode?: string): string {
  if (ragType === "naiverag") return "NaiveRAG";
  return `LightRAG · ${modeLabel(mode)}`;
}
