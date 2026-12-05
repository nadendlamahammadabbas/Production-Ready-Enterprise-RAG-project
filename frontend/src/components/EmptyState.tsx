import React from "react";
import { BookOpen, Layers, ShieldCheck, Sparkles } from "lucide-react";

interface EmptyStateProps {
  onSelectPrompt: (prompt: string) => void;
}

const SUGGESTED_PROMPTS = [
  "Summarize the key enterprise security and refund policies.",
  "Compare our vector retrieval and BM25 ranking approach in a table.",
  "How do I configure IBM Cloud IAM and Watsonx Orchestrate skills?",
  "Plan a step-by-step RAG evaluation checklist using our docs.",
];

export const EmptyState: React.FC<EmptyStateProps> = ({ onSelectPrompt }) => {
  return (
    <div className="max-w-3xl mx-auto px-4 py-10 md:py-16 space-y-8">
      <div className="space-y-3">
        <p className="text-xs font-semibold uppercase tracking-[0.16em] text-accent">
          Enterprise Knowledge Workspace
        </p>
        <h1 className="text-3xl md:text-4xl font-semibold tracking-tight text-ink-primary leading-tight">
          Grounded answers, verified against your documents.
        </h1>
        <p className="text-sm md:text-base text-ink-secondary max-w-xl">
          Hybrid vector + BM25 retrieval, cross-encoder reranking, OWASP LLM guardrails, and
          IBM watsonx Orchestrate &amp; IBM Bob integration.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="p-4 rounded-xl bg-surface-elevated border border-hairline space-y-1.5">
          <Layers className="w-4 h-4 text-accent" />
          <h2 className="text-xs font-semibold text-ink-primary">Hybrid RRF + Rerank</h2>
          <p className="text-xs text-ink-secondary">
            Parent-child chunking with exact lexical + semantic fusion.
          </p>
        </div>
        <div className="p-4 rounded-xl bg-surface-elevated border border-hairline space-y-1.5">
          <ShieldCheck className="w-4 h-4 text-accent" />
          <h2 className="text-xs font-semibold text-ink-primary">Claim Verification</h2>
          <p className="text-xs text-ink-secondary">
            Every response is checked against retrieved passages with a trust badge.
          </p>
        </div>
        <div className="p-4 rounded-xl bg-surface-elevated border border-hairline space-y-1.5">
          <BookOpen className="w-4 h-4 text-accent" />
          <h2 className="text-xs font-semibold text-ink-primary">IBM Enterprise Ready</h2>
          <p className="text-xs text-ink-secondary">
            IBM Cloud IAM, Watsonx Orchestrate skills, and IBM Bob Ask/Plan modes.
          </p>
        </div>
      </div>

      <div className="space-y-2">
        <p className="text-xs font-medium text-ink-muted flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5" /> Try asking
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          {SUGGESTED_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              onClick={() => onSelectPrompt(prompt)}
              className="text-left p-3 rounded-lg border border-hairline bg-surface-bg hover:bg-surface-elevated text-xs text-ink-primary motion-safe-transition"
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
