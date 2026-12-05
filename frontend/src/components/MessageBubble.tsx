import React, { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Activity,
  BookOpen,
  Check,
  Copy,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import type { ChatMessage, SourceRef } from "../types/chat";

interface MessageBubbleProps {
  message: ChatMessage;
  onCopy: (text: string) => void;
  onRegenerate?: () => void;
  onFeedback?: (rating: -1 | 1) => void;
  onOpenSources?: (sources: SourceRef[]) => void;
}

export const MessageBubble: React.FC<MessageBubbleProps> = ({
  message,
  onCopy,
  onRegenerate,
  onFeedback,
  onOpenSources,
}) => {
  const [copied, setCopied] = useState(false);
  const [showStats, setShowStats] = useState(false);

  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl rounded-br-sm px-4 py-2.5 bg-surface-elevated border border-hairline text-sm text-ink-primary whitespace-pre-wrap">
          {message.content}
        </div>
      </div>
    );
  }

  const badge = message.verification_badge;
  const badgeStyle =
    badge === "Verified"
      ? "text-emerald-700 dark:text-emerald-300 bg-emerald-500/10 border-emerald-500/25"
      : badge === "Partially verified"
      ? "text-amber-700 dark:text-amber-300 bg-amber-500/10 border-amber-500/25"
      : "text-ink-secondary bg-surface-elevated border-hairline";

  return (
    <article className="space-y-2.5">
      <div className="prose prose-sm dark:prose-invert max-w-none text-ink-primary leading-relaxed">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content || "..."}</ReactMarkdown>
      </div>

      <div className="flex flex-wrap items-center gap-2 pt-1 text-xs text-ink-muted">
        {badge && (
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[11px] font-medium ${badgeStyle}`}
          >
            {badge === "Verified" ? (
              <ShieldCheck className="w-3 h-3" />
            ) : (
              <ShieldAlert className="w-3 h-3" />
            )}
            {badge}
          </span>
        )}

        <button
          type="button"
          onClick={() => {
            onCopy(message.content);
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          }}
          aria-label="Copy answer"
          className="inline-flex items-center gap-1 px-1.5 py-1 rounded hover:bg-surface-elevated hover:text-ink-primary motion-safe-transition"
        >
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>

        {onRegenerate && (
          <button
            type="button"
            onClick={onRegenerate}
            aria-label="Regenerate response"
            className="inline-flex items-center gap-1 px-1.5 py-1 rounded hover:bg-surface-elevated hover:text-ink-primary motion-safe-transition"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Regenerate</span>
          </button>
        )}

        {onFeedback && (
          <div className="inline-flex items-center gap-0.5">
            <button
              type="button"
              onClick={() => onFeedback(1)}
              aria-label="Helpful"
              className={`p-1 rounded hover:bg-surface-elevated ${
                message.feedback === 1 ? "text-accent" : ""
              }`}
            >
              <ThumbsUp className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => onFeedback(-1)}
              aria-label="Not helpful"
              className={`p-1 rounded hover:bg-surface-elevated ${
                message.feedback === -1 ? "text-red-500" : ""
              }`}
            >
              <ThumbsDown className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {message.sources && message.sources.length > 0 && onOpenSources && (
          <button
            type="button"
            onClick={() => onOpenSources(message.sources || [])}
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-surface-elevated border border-hairline text-ink-primary hover:border-accent motion-safe-transition"
          >
            <BookOpen className="w-3.5 h-3.5 text-accent" />
            <span>Sources ({message.sources.length})</span>
          </button>
        )}

        {(message.latency_ms !== undefined || message.token_stats) && (
          <button
            type="button"
            onClick={() => setShowStats((s) => !s)}
            aria-label="Toggle developer stats"
            className="inline-flex items-center gap-1 px-1.5 py-1 rounded hover:bg-surface-elevated"
          >
            <Activity className="w-3.5 h-3.5" />
            <span>Stats</span>
          </button>
        )}
      </div>

      {showStats && (
        <div className="p-2.5 rounded-lg glass-surface border border-hairline text-[11px] text-ink-secondary grid grid-cols-2 sm:grid-cols-4 gap-2">
          <div>
            <span className="text-ink-muted block">Latency</span>
            <span>{message.latency_ms ?? 0} ms</span>
          </div>
          <div>
            <span className="text-ink-muted block">Cache</span>
            <span>{message.cache_type || "none"}</span>
          </div>
          <div>
            <span className="text-ink-muted block">Intent / Style</span>
            <span>
              {message.intent || "quick_fact"} / {message.style || "auto"}
            </span>
          </div>
          <div>
            <span className="text-ink-muted block">Tokens Saved</span>
            <span>{message.token_stats?.tokens_saved ?? 0}</span>
          </div>
        </div>
      )}
    </article>
  );
};
