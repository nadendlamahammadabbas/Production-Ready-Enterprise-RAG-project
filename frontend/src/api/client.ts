import type {
  AnswerStyle,
  ConversationSummary,
  DocumentItem,
  SourceRef,
  VerificationBadge,
} from "../types/chat";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";

function authHeaders(token: string): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export interface StreamCallbacks {
  onMetadata?: (meta: {
    conversation_id: string;
    intent: string;
    style: string;
    cache_type: string;
  }) => void;
  onToken?: (text: string) => void;
  onDone?: (done: {
    conversation_id: string;
    message_id: string;
    sources: SourceRef[];
    citations: string[];
    verification_badge: VerificationBadge;
    faithfulness_score: number;
    token_stats: Record<string, number>;
    usage: Record<string, number>;
    latency_ms: number;
    cached: boolean;
  }) => void;
}

export async function streamChat(
  params: {
    message: string;
    conversationId?: string | null;
    namespace?: string;
    answerStyle?: AnswerStyle;
    token: string;
    signal?: AbortSignal;
  },
  callbacks: StreamCallbacks
): Promise<void> {
  const resp = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(params.token),
    },
    body: JSON.stringify({
      message: params.message,
      conversation_id: params.conversationId || undefined,
      namespace: params.namespace || "default",
      answer_style: params.answerStyle || "auto",
    }),
    signal: params.signal,
  });

  if (!resp.ok || !resp.body) {
    throw new Error(`Chat request failed (${resp.status})`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";

    for (const frame of frames) {
      const lines = frame.split("\n");
      let eventType = "message";
      let dataLine = "";
      for (const ln of lines) {
        if (ln.startsWith("event: ")) eventType = ln.slice(7).trim();
        else if (ln.startsWith("data: ")) dataLine = ln.slice(6);
      }
      if (!dataLine) continue;
      const parsed = JSON.parse(dataLine);
      if (eventType === "metadata") callbacks.onMetadata?.(parsed);
      else if (eventType === "token") callbacks.onToken?.(parsed.text || "");
      else if (eventType === "done") callbacks.onDone?.(parsed);
    }
  }
}

export async function fetchConversations(
  token: string,
  query?: string
): Promise<ConversationSummary[]> {
  const url = query
    ? `${API_BASE}/conversations?q=${encodeURIComponent(query)}`
    : `${API_BASE}/conversations`;
  const resp = await fetch(url, { headers: authHeaders(token) });
  if (!resp.ok) return [];
  const data = await resp.json();
  return data.conversations || [];
}

export async function deleteConversation(id: string, token: string): Promise<void> {
  await fetch(`${API_BASE}/conversations/${id}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
}

export async function fetchDocuments(token: string, namespace = "default"): Promise<DocumentItem[]> {
  const resp = await fetch(`${API_BASE}/documents?namespace=${encodeURIComponent(namespace)}`, {
    headers: authHeaders(token),
  });
  if (!resp.ok) return [];
  const data = await resp.json();
  return data.documents || [];
}

export async function uploadDocument(
  file: File,
  token: string,
  namespace = "default"
): Promise<{ documents_ingested: number; chunks_indexed: number }> {
  const form = new FormData();
  form.append("file", file);
  form.append("namespace", namespace);
  const resp = await fetch(`${API_BASE}/ingest`, {
    method: "POST",
    headers: authHeaders(token),
    body: form,
  });
  if (!resp.ok) {
    throw new Error(`Upload failed (${resp.status})`);
  }
  return resp.json();
}

export async function deleteDocument(
  docId: string,
  token: string,
  namespace = "default"
): Promise<void> {
  await fetch(
    `${API_BASE}/documents/${encodeURIComponent(docId)}?namespace=${encodeURIComponent(namespace)}`,
    { method: "DELETE", headers: authHeaders(token) }
  );
}

export async function submitFeedback(
  payload: { conversation_id: string; message_id: string; rating: -1 | 1 },
  token: string
): Promise<void> {
  await fetch(`${API_BASE}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(token) },
    body: JSON.stringify(payload),
  });
}

export async function callBobAssist(
  payload: { prompt: string; mode: "ask" | "plan"; namespace?: string },
  token: string
) {
  const resp = await fetch(`${API_BASE}/bob/assist`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(token) },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(`IBM Bob request failed (${resp.status})`);
  return resp.json();
}

export async function callOrchestrateQuery(
  payload: { question: string; namespace?: string },
  token: string
) {
  const resp = await fetch(`${API_BASE}/orchestrate/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(token) },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(`Watson Orchestrate request failed (${resp.status})`);
  return resp.json();
}
