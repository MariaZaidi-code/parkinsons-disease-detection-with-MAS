import { useState, useRef, useEffect } from "react";
import { Send, AlertTriangle, BookOpen } from "lucide-react";
import { askQuestion } from "../api";
import type { AskResponse } from "../types";

const SUGGESTIONS = [
  "What does jitter mean in a voice recording?",
  "How does the Decision Maker know when to stop?",
  "What does the Checker look at before approving an answer?",
  "How is short-term memory different from long-term memory?",
];

// Translate technical source names into plain words.
function plainSourceName(key: string): string {
  const k = key.toLowerCase();
  if (k.includes('knowledge') || k.includes('voice_biomarkers')) return 'Project notes';
  if (k.includes('case') || k.includes('subject') || k.includes('recording')) return 'Your recording';
  if (k.includes('rag') || k.includes('retriev')) return 'Retrieved notes';
  return key.replace(/[_:]/g, ' ');
}

type Props = {
  caseId: string | null;
  caseRunning: boolean;
  /** Compact = the quick question box on the Overview page. */
  compact?: boolean;
  /** Switch to the full "Ask a question" page (Overview link). */
  onOpenFull?: () => void;
};

export default function AskPanel({ caseId, caseRunning, compact = false, onOpenFull }: Props) {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [resp, setResp] = useState<AskResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const answerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    answerRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [resp, err]);

  // Shared by the Overview quick box and the full page — one implementation.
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
      setErr("We could not get an answer right now. Please try again.");
    } finally {
      setBusy(false);
    }
  };

  const answerBlock = resp && (
    <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#0B101B]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5">
        <span className="text-sm font-semibold text-slate-200">Answer</span>
        <span
          className={`rounded px-2 py-0.5 text-[10px] font-mono ${
            resp.fallback_used
              ? "border border-amber-500/50 bg-amber-950 text-amber-300"
              : "border border-emerald-500/50 bg-emerald-950 text-emerald-300"
          }`}
        >
          {resp.fallback_used ? "Backup helper answer" : resp.mode === "mock" ? "Sample answer" : "Live AI answer"}
        </span>
      </div>
      <div className="whitespace-pre-wrap p-4 text-[15px] leading-relaxed text-slate-200">
        {resp.answer}
      </div>
      {resp.sources.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 px-4 pb-3 text-xs text-slate-500">
          <BookOpen className="h-3.5 w-3.5" />
          Based on:
          {resp.sources.map((s) => (
            <span
              key={s}
              className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 font-mono text-[10px] text-slate-400"
            >
              {plainSourceName(s)}
            </span>
          ))}
        </div>
      )}
    </div>
  );

  const askForm = (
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
        placeholder="Ask anything about voice signs, the AI team or your result…"
        className="h-11 flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 text-[15px] text-slate-100 outline-none placeholder:text-slate-500 focus:border-cyan-400/60"
        disabled={busy}
      />
      <button
        type="submit"
        disabled={busy || !q.trim()}
        className="flex h-11 items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-600 px-5 text-sm font-bold tracking-wide text-white disabled:opacity-40"
      >
        {busy ? "…" : <Send className="h-4 w-4" />}
        {busy ? "Asking" : "Ask"}
      </button>
    </form>
  );

  const errorBlock = err && (
    <div className="flex items-start gap-2 rounded-xl border border-rose-500/40 bg-rose-950/40 p-3 text-sm text-rose-200">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      {err}
    </div>
  );

  if (compact) {
    return (
      <div className="space-y-4">
        {askForm}
        {errorBlock}
        <div ref={answerRef}>{answerBlock}</div>
        {!resp && !err && !busy && (
          <p className="text-sm leading-relaxed text-slate-500">
            Type a question and press Ask. The answer appears right here.
            {caseId ? " Your chosen recording is used as context." : ""}
            {caseRunning ? " A check is running right now." : ""}
          </p>
        )}
        {resp && onOpenFull && (
          <button
            onClick={onOpenFull}
            className="text-sm text-cyan-300 underline underline-offset-4 hover:text-cyan-200"
          >
            Open full Ask page
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-[15px] leading-relaxed text-slate-400">
          Answers come from the project&apos;s own notes about voice signs, plus your chosen
          recording when one is selected.
        </p>
        <span className="rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-[11px] text-slate-300">
          {caseId ? (
            <>
              about recording: <span className="text-violet-300">{caseId.split('::').pop() ?? caseId}</span>
            </>
          ) : (
            <>no recording chosen</>
          )}
        </span>
      </div>

      {askForm}

      <div className="flex flex-wrap gap-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => ask(s)}
            disabled={busy}
            className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 transition hover:border-cyan-400/50 hover:text-white disabled:opacity-40"
          >
            {s}
          </button>
        ))}
      </div>

      {errorBlock}

      <div ref={answerRef}>
        {answerBlock}
        {!resp && !err && !busy && (
          <div className="rounded-xl border border-dashed border-slate-700 p-4 text-sm text-slate-500">
            No answer yet — ask a question above.
          </div>
        )}
      </div>
    </div>
  );
}
