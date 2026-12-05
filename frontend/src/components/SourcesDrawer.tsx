import React from "react";
import { FileText, X } from "lucide-react";
import type { SourceRef } from "../types/chat";

interface SourcesDrawerProps {
  sources: SourceRef[] | null;
  onClose: () => void;
}

export const SourcesDrawer: React.FC<SourcesDrawerProps> = ({ sources, onClose }) => {
  if (!sources) return null;

  return (
    <aside
      aria-label="Cited sources"
      className="fixed md:static inset-y-0 right-0 z-40 w-80 flex-shrink-0 border-l border-hairline glass-surface flex flex-col motion-safe-transition"
    >
      <div className="p-3 border-b border-hairline flex items-center justify-between">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-ink-primary">
          Cited Sources ({sources.length})
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close sources"
          className="p-1 rounded hover:bg-surface-elevated text-ink-muted"
        >
          <X className="w-4 h-4" />
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {sources.map((src) => (
          <div
            key={`${src.chunk_id}-${src.index}`}
            className="p-3 rounded-lg bg-surface-elevated border border-hairline space-y-1.5"
          >
            <div className="flex items-center justify-between text-xs">
              <span className="inline-flex items-center gap-1.5 font-medium text-ink-primary truncate">
                <FileText className="w-3.5 h-3.5 text-accent flex-shrink-0" />
                [Source {src.index}] {src.filename}
              </span>
              <span className="text-[11px] text-ink-muted">
                {src.relevance_score.toFixed(2)}
              </span>
            </div>
            <p className="text-xs text-ink-secondary leading-relaxed bg-accent-soft/40 p-2 rounded">
              {src.text_preview}
            </p>
          </div>
        ))}
      </div>
    </aside>
  );
};
