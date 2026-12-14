import { useEffect, useState } from "react";
import { getMemory } from "../api";
import { toPlainWords } from "../plain";

type Kind = "sensory" | "short" | "episodic";

const DEFAULT_TEXT: Record<Kind, string> = {
  sensory: "The current case, as it arrived.",
  short: "Recent activity in this session.",
  episodic: "A past lesson saved for reuse.",
};

/** Plain one-line summary of a memory entry — raw data is never dumped. */
function plainEntry(it: any, kind: Kind): string {
  if (it && typeof it === "object") {
    const text =
      it.feedback || it.fix || it.summary || it.message || it.detail || it.note || it.outcome;
    if (typeof text === "string" && text.trim()) return toPlainWords(text);
    if (typeof it.label === "string" && it.label.trim())
      return toPlainWords(`Last answer was ${it.label}.`);
  }
  return DEFAULT_TEXT[kind];
}

export default function MemoryPanels() {
  const [snap, setSnap] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    getMemory()
      .then(setSnap)
      .catch(() => setErr("We could not reach the memory service. Please start the server and refresh."));
  }, []);

  const sensory = snap?.sensory ?? [];
  const short = snap?.short_term ?? [];
  const episodic = snap?.episodic ?? [];
  const used = snap?.used_entries ?? [];

  const panel = (title: string, items: any[], hint: string, kind: Kind) => (
    <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl p-3">
      <div className="text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wide">
        {title}
      </div>
      <div className="text-[10px] text-slate-500 mb-2">{hint}</div>
      <div className="text-xs text-slate-300 space-y-1.5">
        {items.length === 0 ? (
          <div className="text-slate-600 leading-snug">
            Nothing here yet — run a case to populate this layer.
          </div>
        ) : (
          items
            .slice()
            .reverse()
            .map((it, i) => (
              <div
                key={i}
                className="p-2 bg-slate-950/80 rounded-lg border border-slate-800 leading-snug"
              >
                {plainEntry(it, kind)}
              </div>
            ))
        )}
      </div>
    </div>
  );

  return (
    <div className="space-y-3">
      {err && (
        <div className="text-xs text-rose-300 bg-rose-950/40 border border-rose-500/40 rounded-lg px-3 py-2">
          {err}
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {panel("Current case", sensory, "The case as it arrived, before any checks", "sensory")}
        {panel("This session", short, "Recent activity while the team works", "short")}
        <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl p-3">
          <div className="text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wide">
            Past lessons
          </div>
          <div className="text-[10px] text-slate-500 mb-2">
            Lessons from earlier cases, reused when they match
          </div>
          <div className="text-xs text-slate-300 space-y-1.5">
            {episodic.length === 0 ? (
              <div className="text-slate-600 leading-snug">
                Nothing saved yet — run a second case to see lessons being reused.
              </div>
            ) : (
              episodic
                .slice()
                .reverse()
                .map((it: any, i: number) => {
                  const realIdx = episodic.length - 1 - i;
                  const wasUsed = used.includes(String(realIdx)) || used.includes(String(i));
                  return (
                    <div
                      key={i}
                      className={`p-2 rounded-lg border leading-snug flex items-start justify-between gap-2 ${
                        wasUsed
                          ? "bg-amber-950/40 border-amber-500/40 text-amber-100"
                          : "bg-slate-950/80 border-slate-800"
                      }`}
                    >
                      <span>{plainEntry(it, "episodic")}</span>
                      {wasUsed && (
                        <span className="shrink-0 text-[10px] px-1.5 py-0.5 rounded-full bg-amber-500/20 border border-amber-400/50 text-amber-300">
                          Reused
                        </span>
                      )}
                    </div>
                  );
                })
            )}
          </div>
        </div>
      </div>
      <div className="text-[11px] text-slate-500">
        {used.length
          ? "Some past lessons were reused in this session."
          : "No past lessons have been reused yet."}
      </div>
    </div>
  );
}
