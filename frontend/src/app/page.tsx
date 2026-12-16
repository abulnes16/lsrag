import type { Metadata } from "next";
import ChatModule from "@/components/chat/ChatModule";

export const metadata: Metadata = {
  title: "LSRAG: Chat",
  description: "Ask a local knowledge base with NaiveRAG or LightRAG.",
};

export default function Home() {
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <ChatModule />
    </div>
  );
}
