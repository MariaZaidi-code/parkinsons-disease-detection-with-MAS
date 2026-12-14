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
    <div className="bg-white border border-slate-200 shadow-sm rounded-xl p-4">
      <div className="text-sm font-semibold text-slate-900 mb-1">
        {title}
      </div>
      <div className="text-xs text-slate-500 mb-3">{hint}</div>
      <div className="text-[13px] text-slate-600 space-y-2">
        {items.length === 0 ? (
          <div className="text-slate-400 leading-relaxed">
            Nothing here yet — run a case to populate this layer.
          </div>
        ) : (
          items
            .slice()
            .reverse()
            .map((it, i) => (
              <div
                key={i}
                className="p-2.5 bg-slate-50 rounded-lg border border-slate-200 leading-relaxed"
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
        <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
          {err}
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {panel("Current case", sensory, "The case as it arrived, before any checks", "sensory")}
        {panel("This session", short, "Recent activity while the team works", "short")}
        <div className="bg-white border border-slate-200 shadow-sm rounded-xl p-4">
          <div className="text-sm font-semibold text-slate-900 mb-1">
            Past lessons
          </div>
          <div className="text-xs text-slate-500 mb-3">
            Lessons from earlier cases, reused when they match
          </div>
          <div className="text-[13px] text-slate-600 space-y-2">
            {episodic.length === 0 ? (
              <div className="text-slate-400 leading-relaxed">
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
                      className={`p-2.5 rounded-lg border leading-relaxed flex items-start justify-between gap-2 ${
                        wasUsed
                          ? "bg-amber-50 border-amber-200 text-amber-900"
                          : "bg-slate-50 border-slate-200"
                      }`}
                    >
                      <span>{plainEntry(it, "episodic")}</span>
                      {wasUsed && (
                        <span className="shrink-0 text-[11px] px-2 py-0.5 rounded-full bg-amber-100 border border-amber-200 text-amber-800">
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
      <div className="text-xs text-slate-500">
        {used.length
          ? "Some past lessons were reused in this session."
          : "No past lessons have been reused yet."}
      </div>
    </div>
  );
}
