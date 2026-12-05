import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { asmrAudio } from "../audio/asmrAudio";

describe("Enterprise RAG Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/conversations")) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ conversations: [] }),
          });
        }
        if (url.includes("/documents")) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ documents: [] }),
          });
        }
        return Promise.resolve({ ok: true, json: async () => ({}) });
      })
    );
  });

  it("renders empty state with suggested prompts and toggles theme & audio mute", () => {
    render(<App />);
    expect(screen.getByText(/Grounded answers, verified against your documents/i)).toBeInTheDocument();

    const themeBtn = screen.getByLabelText("Toggle color theme");
    fireEvent.click(themeBtn);
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    const muteBtn = screen.getByLabelText(/Mute UI sounds|Unmute UI sounds/i);
    const before = asmrAudio.isMuted();
    fireEvent.click(muteBtn);
    expect(asmrAudio.isMuted()).toBe(!before);
  });

  it("streams SSE tokens, shows verification badge, and opens Sources drawer", async () => {
    const encoder = new TextEncoder();
    const ssePayload =
      'event: metadata\ndata: {"conversation_id":"conv-1","intent":"quick_fact","style":"auto","cache_type":"none"}\n\n' +
      'event: token\ndata: {"text":"Refunds are 30 days."}\n\n' +
      'event: done\ndata: {"conversation_id":"conv-1","message_id":"m-1","sources":[{"index":1,"filename":"policy.pdf","doc_id":"d1","chunk_id":"c1","relevance_score":0.94,"text_preview":"Full 30-day refund."}],"citations":["policy.pdf"],"verification_badge":"Verified","faithfulness_score":1.0,"token_stats":{"tokens_saved":40},"usage":{},"latency_ms":15.2,"cached":false}\n\n';

    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("/chat")) {
          const stream = new ReadableStream({
            start(controller) {
              controller.enqueue(encoder.encode(ssePayload));
              controller.close();
            },
          });
          return Promise.resolve(
            new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } })
          );
        }
        return Promise.resolve({
          ok: true,
          json: async () => ({ conversations: [], documents: [] }),
        });
      })
    );

    render(<App />);
    const input = screen.getByLabelText("Chat message input");
    fireEvent.change(input, { target: { value: "What is the refund policy?" } });
    fireEvent.click(screen.getByLabelText("Send message"));

    await waitFor(() => {
      expect(screen.getByText("Refunds are 30 days.")).toBeInTheDocument();
    });
    expect(screen.getByText("Verified")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Sources (1)"));
    expect(screen.getByText(/Full 30-day refund/i)).toBeInTheDocument();
  });
});
