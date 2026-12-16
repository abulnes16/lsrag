import type { Metadata } from "next";
import ExperimentWorkspace from "@/components/experiment/ExperimentWorkspace";

export const metadata: Metadata = {
  title: "LSRAG: Experiment",
  description: "Compare NaiveRAG and LightRAG answers, with optional metrics.",
};

export default function ExperimentPage() {
  return <ExperimentWorkspace />;
}
