import { useState, useRef, useEffect } from "react";
import { Send, Sparkles, AlertTriangle, BookOpen } from "lucide-react";
import { askQuestion } from "../api";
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
    } catch (e: any) {
      setErr(`Ask failed (${e?.message ?? "network error"}). Is the backend running on :8000?`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <h2 className="text-lg font-bold text-white flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-cyan-400" />
          Ask &amp; Explain
        </h2>
        <span className="text-[11px] font-mono px-2 py-1 rounded bg-slate-900 border border-slate-700 text-slate-300">
          {caseId ? (
            <>
              context: <span className="text-violet-300">{caseId}</span>
            </>
          ) : (
            <>context: knowledge base only (no case selected)</>
          )}
        </span>
      </div>

      <p className="text-xs text-slate-400 leading-relaxed">
        Answers are grounded by retrieval over the{" "}
        <span className="font-mono text-slate-300">knowledge/</span> notes
        (voice biomarkers + system architecture), split into passages with a
        relevance threshold — off-topic questions get an honest "no relevant
        passages" instead of forced context. In live mode the configured LLM
        writes the answer; if the endpoint is unreachable the retrieved
        passages are shown verbatim and flagged <b>fallback</b>. In mock mode
        the answer is assembled from the retrieved passages and labelled{" "}
        <b>MOCK</b>. Teaching prototype — not a medical device.
      </p>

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
          placeholder="Ask anything about voice biomarkers, the pipeline, or this case…"
          className="flex-1 px-3 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-sm text-slate-100 placeholder:text-slate-500 outline-none focus:border-cyan-400/60"
          disabled={busy}
        />
        <button
          type="submit"
          disabled={busy || !q.trim()}
          className="px-4 py-2.5 rounded-xl text-xs font-bold tracking-wider bg-gradient-to-r from-cyan-500 to-violet-600 text-white disabled:opacity-40 flex items-center gap-2"
        >
          {busy ? "…" : <Send className="w-3.5 h-3.5" />}
          {busy ? "ASKING" : "ASK"}
        </button>
      </form>

      <div className="flex flex-wrap gap-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => ask(s)}
            disabled={busy}
            className="px-2.5 py-1 rounded-full text-[11px] text-slate-300 bg-slate-900 border border-slate-700 hover:border-cyan-400/50 hover:text-white transition disabled:opacity-40"
          >
            {s}
          </button>
        ))}
      </div>

      {err && (
        <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-500/40 text-xs text-rose-200 flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          {err}
        </div>
      )}

      <div ref={answerRef}>
        {resp && (
          <div className="rounded-xl bg-[#0E1422] border border-slate-800 overflow-hidden">
            <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between gap-2 flex-wrap">
              <span className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
                Answer
              </span>
              <span className="flex items-center gap-2">
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-950 border border-slate-700 text-cyan-300">
                  {resp.mode === "mock" ? "LLM: MOCK" : `LLM: ${resp.mode}`}
                </span>
                {resp.fallback_used ? (
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-950 border border-amber-500/50 text-amber-300">
                    FALLBACK (endpoint down — raw passages)
                  </span>
                ) : resp.mode === "mock" ? (
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-950 border border-sky-500/50 text-sky-300">
                    MOCK · assembled from retrieved passages
                  </span>
                ) : (
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-950 border border-emerald-500/50 text-emerald-300">
                    LLM ANSWER
                  </span>
                )}
              </span>
            </div>
            <div className="p-4 text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
              {resp.answer}
            </div>
            <div className="px-4 pb-3 flex items-start gap-2 flex-wrap">
              <BookOpen className="w-3.5 h-3.5 text-slate-500 mt-0.5" />
              {resp.sources.map((s) => (
                <span
                  key={s}
                  className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-950 border border-slate-700 text-slate-400"
                >
                  {s}
                </span>
              ))}
            </div>
          </div>
        )}
        {!resp && !err && !busy && (
          <div className="p-4 rounded-xl border border-dashed border-slate-700 text-xs text-slate-500">
            No answer yet — ask a question above. The case you selected in the
            header is passed as context automatically
            {caseRunning ? " (a run is in progress)" : ""}.
          </div>
        )}
      </div>
    </div>
  );
}
