export type AnswerStyle = "auto" | "concise" | "detailed" | "beginner" | "expert";
export type AssistantMode = "rag" | "bob_ask" | "bob_plan" | "orchestrate";
export type VerificationBadge = "Verified" | "Partially verified" | "Not enough evidence";

export interface SourceRef {
  index: number;
  filename: string;
  doc_id: string;
  chunk_id: string;
  relevance_score: number;
  text_preview: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceRef[];
  citations?: string[];
  verification_badge?: VerificationBadge;
  faithfulness_score?: number;
  intent?: string;
  style?: string;
  cache_type?: string;
  latency_ms?: number;
  token_stats?: Record<string, number>;
  usage?: Record<string, number>;
  feedback?: -1 | 1 | null;
}

export interface ConversationSummary {
  id: string;
  title: string;
  namespace: string;
  updated_at: string;
}

export interface DocumentItem {
  doc_id: string;
  filename: string;
  file_type: string;
  chunk_count: number;
  ingested_at: string;
}
