import { useEffect, useRef, useState } from "react";
import { Menu, Paperclip, Send, Square } from "lucide-react";
import {
  callBobAssist,
  callOrchestrateQuery,
  deleteConversation,
  deleteDocument,
  fetchConversations,
  fetchDocuments,
  streamChat,
  submitFeedback,
  uploadDocument,
} from "./api/client";
import { asmrAudio } from "./audio/asmrAudio";
import { EmptyState } from "./components/EmptyState";
import { AuditLogisticsWorkspace } from "./components/AuditLogisticsWorkspace";
import { MessageBubble } from "./components/MessageBubble";
import { Sidebar } from "./components/Sidebar";
import { SourcesDrawer } from "./components/SourcesDrawer";
import type {
  AnswerStyle,
  AssistantMode,
  ChatMessage,
  ConversationSummary,
  DocumentItem,
  SourceRef,
} from "./types/chat";

export function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [dark, setDark] = useState(false);
  const [muted, setMuted] = useState(() => asmrAudio.isMuted());
  const [volume, setVolume] = useState(() => asmrAudio.getVolume());
  const [apiToken, setApiToken] = useState(() => localStorage.getItem("rag_token") || "my-test-token-123");
  const [answerStyle, setAnswerStyle] = useState<AnswerStyle>("auto");
  const [assistantMode, setAssistantMode] = useState<AssistantMode>("rag");
  const [activeTab, setActiveTab] = useState<"chat" | "workspace">("chat");

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [documents, setDocuments] = useState<DocumentItem[]>([]);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [activeSources, setActiveSources] = useState<SourceRef[] | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const attachRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    localStorage.setItem("rag_token", apiToken);
  }, [apiToken]);

  useEffect(() => {
    void fetchConversations(apiToken, searchQuery).then(setConversations);
  }, [apiToken, searchQuery]);

  useEffect(() => {
    void fetchDocuments(apiToken).then(setDocuments);
  }, [apiToken]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        handleNewChat();
      } else if (e.key === "/" && document.activeElement?.tagName !== "TEXTAREA" && document.activeElement?.tagName !== "INPUT") {
        e.preventDefault();
        setSidebarOpen(true);
        searchRef.current?.focus();
      } else if (e.key === "Escape" && streaming) {
        abortRef.current?.abort();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [streaming]);

  const handleNewChat = () => {
    asmrAudio.play("toggle");
    setActiveConvId(null);
    setMessages([]);
    setActiveSources(null);
  };

  const handleUpload = async (file: File) => {
    try {
      setStatusNote(`Indexing ${file.name}...`);
      await uploadDocument(file, apiToken);
      const updated = await fetchDocuments(apiToken);
      setDocuments(updated);
      setStatusNote(`Indexed ${file.name}`);
      asmrAudio.play("receive");
    } catch (err) {
      setStatusNote(err instanceof Error ? err.message : "Upload failed");
    }
  };

  const sendPrompt = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || streaming) return;

    asmrAudio.play("send");
    setInput("");
    setStatusNote(null);

    const userMsg: ChatMessage = { id: `u-${Date.now()}`, role: "user", content: trimmed };
    const assistantId = `a-${Date.now()}`;
    const assistantPlaceholder: ChatMessage = { id: assistantId, role: "assistant", content: "" };

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      if (assistantMode === "bob_ask" || assistantMode === "bob_plan") {
        const res = await callBobAssist(
          { prompt: trimmed, mode: assistantMode === "bob_plan" ? "plan" : "ask" },
          apiToken
        );
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  content: res.answer,
                  sources: res.sources || [],
                  verification_badge: "Verified",
                }
              : m
          )
        );
      } else if (assistantMode === "orchestrate") {
        const res = await callOrchestrateQuery({ question: trimmed }, apiToken);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: res.answer, citations: res.citations || [], verification_badge: "Verified" }
              : m
          )
        );
      } else {
        await streamChat(
          {
            message: trimmed,
            conversationId: activeConvId,
            answerStyle,
            token: apiToken,
            signal: controller.signal,
          },
          {
            onMetadata: (meta) => {
              setActiveConvId(meta.conversation_id);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? { ...m, intent: meta.intent, style: meta.style, cache_type: meta.cache_type }
                    : m
                )
              );
            },
            onToken: (text) => {
              setMessages((prev) =>
                prev.map((m) => (m.id === assistantId ? { ...m, content: m.content + text } : m))
              );
            },
            onDone: (done) => {
              setActiveConvId(done.conversation_id);
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        id: done.message_id || assistantId,
                        sources: done.sources,
                        citations: done.citations,
                        verification_badge: done.verification_badge,
                        faithfulness_score: done.faithfulness_score,
                        token_stats: done.token_stats,
                        usage: done.usage,
                        latency_ms: done.latency_ms,
                      }
                    : m
                )
              );
              void fetchConversations(apiToken, searchQuery).then(setConversations);
            },
          }
        );
      }
      asmrAudio.play("receive");
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        setStatusNote("Generation stopped.");
      } else {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: err instanceof Error ? `Error: ${err.message}` : "Request failed." }
              : m
          )
        );
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  return (
    <div className="h-screen w-screen flex overflow-hidden bg-surface-bg text-ink-primary">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        conversations={conversations}
        activeConvId={activeConvId}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        onSelectConversation={(id) => {
          setActiveConvId(id);
          asmrAudio.play("toggle");
        }}
        onDeleteConversation={(id) => {
          void deleteConversation(id, apiToken).then(() => {
            setConversations((prev) => prev.filter((c) => c.id !== id));
            if (activeConvId === id) handleNewChat();
          });
        }}
        onNewChat={handleNewChat}
        documents={documents}
        onUploadFile={(f) => void handleUpload(f)}
        onDeleteDocument={(docId) => {
          void deleteDocument(docId, apiToken).then(() =>
            setDocuments((prev) => prev.filter((d) => d.doc_id !== docId))
          );
        }}
        answerStyle={answerStyle}
        onAnswerStyleChange={(s) => {
          setAnswerStyle(s);
          asmrAudio.play("toggle");
        }}
        assistantMode={assistantMode}
        onAssistantModeChange={(m) => {
          setAssistantMode(m);
          asmrAudio.play("toggle");
        }}
        dark={dark}
        onToggleTheme={() => {
          setDark((d) => !d);
          asmrAudio.play("toggle");
        }}
        muted={muted}
        volume={volume}
        onToggleMute={() => {
          const next = !muted;
          asmrAudio.setMuted(next);
          setMuted(next);
        }}
        onVolumeChange={(v) => {
          asmrAudio.setVolume(v);
          setVolume(v);
          if (muted && v > 0) {
            asmrAudio.setMuted(false);
            setMuted(false);
          }
        }}
        apiToken={apiToken}
        onApiTokenChange={setApiToken}
        searchInputRef={searchRef}
      />

      <main className="flex-1 flex flex-col min-w-0">
        <header className="h-12 px-4 border-b border-hairline flex items-center justify-between">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setSidebarOpen((o) => !o);
                asmrAudio.play("toggle");
              }}
              aria-label="Toggle sidebar"
              className="p-1.5 rounded-md hover:bg-surface-elevated text-ink-secondary"
            >
              <Menu className="w-4 h-4" />
            </button>
            <span className="text-sm font-medium text-ink-primary">Enterprise RAG</span>
            <span className="text-[11px] px-2 py-0.5 rounded-full bg-surface-elevated border border-hairline text-ink-secondary">
              {assistantMode === "rag"
                ? "Hybrid RAG"
                : assistantMode === "bob_ask"
                ? "IBM Bob Ask"
                : assistantMode === "bob_plan"
                ? "IBM Bob Plan"
                : "Watson Orchestrate"}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setActiveTab("chat")}
              className={`px-2.5 py-1 text-xs rounded-md border ${
                activeTab === "chat"
                  ? "bg-brand-accent text-white border-transparent"
                  : "border-hairline text-ink-secondary"
              }`}
            >
              Chat
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("workspace")}
              className={`px-2.5 py-1 text-xs rounded-md border ${
                activeTab === "workspace"
                  ? "bg-brand-accent text-white border-transparent"
                  : "border-hairline text-ink-secondary"
              }`}
            >
              Audit &amp; Logistics
            </button>
          </div>
          {statusNote && <span className="text-xs text-ink-muted">{statusNote}</span>}
        </header>

        {activeTab === "workspace" ? (
          <div className="flex-1 overflow-y-auto">
            <AuditLogisticsWorkspace apiToken={apiToken} />
          </div>
        ) : (
          <>
        <div className="flex-1 overflow-y-auto" aria-live="polite">
          {messages.length === 0 ? (
            <EmptyState onSelectPrompt={(p) => void sendPrompt(p)} />
          ) : (
            <div className="max-w-3xl mx-auto px-4 py-6 space-y-6">
              {messages.map((msg, idx) => (
                <MessageBubble
                  key={msg.id}
                  message={msg}
                  onCopy={(text) => {
                    void navigator.clipboard?.writeText(text);
                    asmrAudio.play("copy");
                  }}
                  onRegenerate={
                    msg.role === "assistant" && idx === messages.length - 1
                      ? () => {
                          const prevUser = [...messages].reverse().find((m) => m.role === "user");
                          if (prevUser) void sendPrompt(prevUser.content);
                        }
                      : undefined
                  }
                  onFeedback={
                    msg.role === "assistant" && activeConvId
                      ? (rating) => {
                          void submitFeedback(
                            { conversation_id: activeConvId, message_id: msg.id, rating },
                            apiToken
                          );
                          setMessages((prev) =>
                            prev.map((m) => (m.id === msg.id ? { ...m, feedback: rating } : m))
                          );
                        }
                      : undefined
                  }
                  onOpenSources={(srcs) => {
                    setActiveSources(srcs);
                    asmrAudio.play("toggle");
                  }}
                />
              ))}
              <div ref={endRef} />
            </div>
          )}
        </div>

        <footer className="p-3 md:p-4 border-t border-hairline bg-surface-bg">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void sendPrompt(input);
            }}
            className="max-w-3xl mx-auto flex items-end gap-2 p-2 rounded-xl bg-surface-elevated border border-hairline focus-within:border-accent motion-safe-transition"
          >
            <button
              type="button"
              onClick={() => attachRef.current?.click()}
              aria-label="Attach document"
              className="p-2 rounded-lg text-ink-secondary hover:bg-surface-bg hover:text-ink-primary"
            >
              <Paperclip className="w-4 h-4" />
            </button>
            <input
              ref={attachRef}
              type="file"
              accept=".pdf,.docx,.txt,.md,.html"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUpload(f);
                e.target.value = "";
              }}
            />

            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendPrompt(input);
                }
              }}
              placeholder="Ask a question grounded in your enterprise docs..."
              aria-label="Chat message input"
              className="flex-1 resize-none bg-transparent py-1.5 text-sm text-ink-primary placeholder:text-ink-muted focus:outline-none max-h-36"
            />

            {streaming ? (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                aria-label="Stop generation"
                className="p-2 rounded-lg bg-ink-primary text-surface-bg hover:opacity-90"
              >
                <Square className="w-4 h-4" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                aria-label="Send message"
                className="p-2 rounded-lg bg-accent text-white disabled:opacity-40 hover:bg-accent-hover motion-safe-transition"
              >
                <Send className="w-4 h-4" />
              </button>
            )}
          </form>
        </footer>
          </>
        )}
      </main>

      <SourcesDrawer sources={activeSources} onClose={() => setActiveSources(null)} />
    </div>
  );
}

export default App;
