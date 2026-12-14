import { useState, useRef, useEffect } from "react";
import { Send, Sparkles, AlertTriangle, BookOpen } from "lucide-react";
import { askQuestion } from "../api";
import { sourceLabel } from "../plain";
import type { AskResponse } from "../types";

const SUGGESTIONS = [
  "What is jitter and why does it matter?",
  "How does the Tree-of-Thought loop decide when to stop?",
  "What does the critic check before approving an answer?",
  "What is the difference between episodic and short-term memory?",
];

type Props = { caseId: string | null; caseRunning: boolean };

export default function AskPanel({ caseId, caseRunning }: Props) {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [resp, setResp] = useState<AskResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const answerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    answerRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [resp, err]);

  const ask = async (question: string) => {
    const trimmed = question.trim();
    if (!trimmed || busy) return;
    setBusy(true);
    setErr(null);
    setResp(null);
    try {
      const r = await askQuestion(trimmed, caseId);
      setResp(r);
      setQ("");
    } catch {
      setErr("We could not reach the server. Please try again in a moment.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-teal-700" />
            Ask a question
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Plain-English answers from the project library — no scores or measurements.
          </p>
        </div>
        <span className="text-[11px] px-2.5 py-1 rounded-full bg-slate-50 border border-slate-200 text-slate-600">
          {caseId ? (
            <>
              Selected case: <span className="font-medium text-slate-800">{caseId}</span>
            </>
          ) : (
            <>No case selected — library answers only</>
          )}
        </span>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(q);
        }}
        className="flex gap-2"
      >
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Ask anything about voice features, how the screening works, or this case…"
          className="flex-1 px-3.5 py-2.5 rounded-lg bg-white border border-slate-300 text-sm text-slate-800 placeholder:text-slate-400 outline-none focus:border-teal-600 focus:ring-1 focus:ring-teal-600"
          disabled={busy}
        />
        <button
          type="submit"
          disabled={busy || !q.trim()}
          className="px-4 py-2.5 rounded-lg text-[13px] font-semibold bg-teal-700 text-white hover:bg-teal-800 disabled:opacity-40 shadow-sm flex items-center gap-2"
        >
          {busy ? "…" : <Send className="w-3.5 h-3.5" />}
          {busy ? "Asking…" : "Ask"}
        </button>
      </form>

      <div className="flex flex-wrap gap-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => ask(s)}
            disabled={busy}
            className="px-3 py-1.5 rounded-full text-xs text-slate-600 bg-white border border-slate-300 hover:border-teal-600 hover:text-teal-800 transition disabled:opacity-40"
          >
            {s}
          </button>
        ))}
      </div>

      {err && (
        <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-700 flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          {err}
        </div>
      )}

      <div ref={answerRef}>
        {resp && (
          <div className="rounded-xl bg-white border border-slate-200 shadow-sm overflow-hidden">
            <div className="px-5 py-3 border-b border-slate-100 flex items-center justify-between gap-2 flex-wrap">
              <span className="text-sm font-semibold text-slate-900">
                Answer
              </span>
              {resp.fallback_used ? (
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-amber-50 border border-amber-200 text-amber-800">
                  From the library
                </span>
              ) : resp.mode === "mock" ? (
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-teal-50 border border-teal-200 text-teal-800">
                  Library answer
                </span>
              ) : (
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800">
                  AI answer
                </span>
              )}
            </div>
            <div className="p-5 text-[15px] text-slate-700 leading-relaxed whitespace-pre-wrap">
              {resp.answer}
            </div>
            <div className="px-5 pb-4 flex items-start gap-2 flex-wrap">
              <BookOpen className="w-3.5 h-3.5 text-slate-400 mt-0.5" />
              {[...new Set(resp.sources.map(sourceLabel))].map((label) => (
                <span
                  key={label}
                  className="text-[11px] px-2 py-0.5 rounded-full bg-slate-50 border border-slate-200 text-slate-500"
                >
                  {label}
                </span>
              ))}
            </div>
          </div>
        )}
        {!resp && !err && !busy && (
          <div className="p-4 rounded-lg bg-slate-50 border border-dashed border-slate-200 text-sm text-slate-500 leading-relaxed">
            No answer yet — ask a question above. The case you selected above
            is included as context automatically
            {caseRunning ? " (a run is in progress)" : ""}.
          </div>
        )}
      </div>
    </div>
  );
}
