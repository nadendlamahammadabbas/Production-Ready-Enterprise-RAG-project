import React, { useRef } from "react";
import {
  FileText,
  MessageSquare,
  Moon,
  Plus,
  Search,
  Sun,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import type {
  AnswerStyle,
  AssistantMode,
  ConversationSummary,
  DocumentItem,
} from "../types/chat";

interface SidebarProps {
  open: boolean;
  onClose: () => void;
  conversations: ConversationSummary[];
  activeConvId: string | null;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  onNewChat: () => void;
  documents: DocumentItem[];
  onUploadFile: (file: File) => void;
  onDeleteDocument: (docId: string) => void;
  answerStyle: AnswerStyle;
  onAnswerStyleChange: (style: AnswerStyle) => void;
  assistantMode: AssistantMode;
  onAssistantModeChange: (mode: AssistantMode) => void;
  dark: boolean;
  onToggleTheme: () => void;
  muted: boolean;
  volume: number;
  onToggleMute: () => void;
  onVolumeChange: (v: number) => void;
  apiToken: string;
  onApiTokenChange: (t: string) => void;
  searchInputRef: React.RefObject<HTMLInputElement>;
}

export const Sidebar: React.FC<SidebarProps> = ({
  open,
  onClose,
  conversations,
  activeConvId,
  searchQuery,
  onSearchChange,
  onSelectConversation,
  onDeleteConversation,
  onNewChat,
  documents,
  onUploadFile,
  onDeleteDocument,
  answerStyle,
  onAnswerStyleChange,
  assistantMode,
  onAssistantModeChange,
  dark,
  onToggleTheme,
  muted,
  volume,
  onToggleMute,
  onVolumeChange,
  apiToken,
  onApiTokenChange,
  searchInputRef,
}) => {
  const fileRef = useRef<HTMLInputElement>(null);

  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/25 backdrop-blur-sm md:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside
        aria-label="Workspace navigation"
        className={`fixed md:static inset-y-0 left-0 z-40 w-72 flex-shrink-0 flex flex-col border-r border-hairline glass-surface motion-safe-transition ${
          open ? "translate-x-0" : "-translate-x-full md:translate-x-0 md:hidden"
        }`}
      >
        <div className="p-3 flex items-center justify-between border-b border-hairline">
          <button
            type="button"
            onClick={onNewChat}
            className="flex-1 flex items-center justify-center gap-2 px-3 py-2 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent-hover motion-safe-transition"
          >
            <Plus className="w-4 h-4" />
            New Chat
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close sidebar"
            className="ml-2 p-2 rounded-lg text-ink-secondary hover:bg-surface-elevated md:hidden"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-3 border-b border-hairline">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-ink-muted" />
            <input
              ref={searchInputRef}
              type="search"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder="Search chats ( / )"
              aria-label="Search conversations"
              className="w-full pl-8 pr-2.5 py-1.5 text-xs rounded-md bg-surface-elevated border border-hairline text-ink-primary placeholder:text-ink-muted focus:outline-none focus:ring-1 focus:ring-accent"
            />
          </div>
        </div>

        <nav className="flex-1 overflow-y-auto p-2 space-y-4">
          <div>
            <p className="px-2 mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
              Conversations
            </p>
            {conversations.length === 0 ? (
              <p className="px-2 text-xs text-ink-muted">No conversations yet.</p>
            ) : (
              <ul className="space-y-0.5">
                {conversations.map((c) => (
                  <li key={c.id} className="group flex items-center">
                    <button
                      type="button"
                      onClick={() => onSelectConversation(c.id)}
                      className={`flex-1 flex items-center gap-2 px-2.5 py-1.5 rounded-md text-left text-xs truncate motion-safe-transition ${
                        activeConvId === c.id
                          ? "bg-accent-soft text-accent font-medium"
                          : "text-ink-secondary hover:bg-surface-elevated"
                      }`}
                    >
                      <MessageSquare className="w-3.5 h-3.5 flex-shrink-0" />
                      <span className="truncate">{c.title}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteConversation(c.id)}
                      aria-label={`Delete ${c.title}`}
                      className="opacity-0 group-hover:opacity-100 p-1 text-ink-muted hover:text-red-600 motion-safe-transition"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div>
            <div className="px-2 mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
                Knowledge Docs ({documents.length})
              </span>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="text-xs text-accent hover:underline flex items-center gap-1"
              >
                <Upload className="w-3 h-3" /> Add
              </button>
              <input
                ref={fileRef}
                type="file"
                accept=".pdf,.docx,.txt,.md,.html"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onUploadFile(f);
                  e.target.value = "";
                }}
              />
            </div>
            {documents.length === 0 ? (
              <p className="px-2 text-xs text-ink-muted">No indexed documents.</p>
            ) : (
              <ul className="space-y-0.5">
                {documents.map((d) => (
                  <li key={d.doc_id} className="group flex items-center justify-between px-2 py-1 text-xs text-ink-secondary">
                    <span className="flex items-center gap-1.5 truncate">
                      <FileText className="w-3.5 h-3.5 flex-shrink-0 text-ink-muted" />
                      <span className="truncate">{d.filename}</span>
                    </span>
                    <button
                      type="button"
                      onClick={() => onDeleteDocument(d.doc_id)}
                      aria-label={`Remove ${d.filename}`}
                      className="opacity-0 group-hover:opacity-100 p-1 text-ink-muted hover:text-red-600"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </nav>

        <div className="p-3 border-t border-hairline space-y-2.5 text-xs">
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1 text-ink-muted">
              Mode
              <select
                value={assistantMode}
                onChange={(e) => onAssistantModeChange(e.target.value as AssistantMode)}
                className="px-2 py-1 rounded bg-surface-elevated border border-hairline text-ink-primary"
              >
                <option value="rag">RAG Chat</option>
                <option value="bob_ask">IBM Bob Ask</option>
                <option value="bob_plan">IBM Bob Plan</option>
                <option value="orchestrate">Orchestrate</option>
              </select>
            </label>
            <label className="flex flex-col gap-1 text-ink-muted">
              Style
              <select
                value={answerStyle}
                onChange={(e) => onAnswerStyleChange(e.target.value as AnswerStyle)}
                className="px-2 py-1 rounded bg-surface-elevated border border-hairline text-ink-primary"
              >
                <option value="auto">Auto</option>
                <option value="concise">Concise</option>
                <option value="detailed">Detailed</option>
                <option value="beginner">Beginner</option>
                <option value="expert">Expert</option>
              </select>
            </label>
          </div>

          <input
            type="password"
            value={apiToken}
            onChange={(e) => onApiTokenChange(e.target.value)}
            placeholder="Bearer API Key / IBM IAM JWT"
            aria-label="API bearer token"
            className="w-full px-2 py-1 rounded bg-surface-elevated border border-hairline text-ink-primary placeholder:text-ink-muted"
          />

          <div className="flex items-center justify-between pt-1">
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label="Toggle color theme"
              className="flex items-center gap-1.5 px-2 py-1 rounded hover:bg-surface-elevated text-ink-secondary"
            >
              {dark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              {dark ? "Light" : "Dark"}
            </button>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onToggleMute}
                aria-label={muted ? "Unmute UI sounds" : "Mute UI sounds"}
                className="p-1 rounded hover:bg-surface-elevated text-ink-secondary"
              >
                {muted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
              </button>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={muted ? 0 : volume}
                onChange={(e) => onVolumeChange(parseFloat(e.target.value))}
                aria-label="UI sound volume"
                className="w-16 accent-[var(--accent)]"
              />
            </div>
          </div>
        </div>
      </aside>
    </>
  );
};
