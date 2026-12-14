import { useEffect, useState } from "react";
import { getMemory } from "../api";

export default function MemoryPanels() {
  const [snap, setSnap] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    getMemory()
      .then(setSnap)
      .catch(() => setErr("memory endpoint unreachable — start the backend"));
  }, []);

  const sensory = snap?.sensory ?? [];
  const short = snap?.short_term ?? [];
  const episodic = snap?.episodic ?? [];
  const used = snap?.used_entries ?? [];

  const panel = (title: string, items: any[], hint: string) => (
    <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl p-3">
      <div className="text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wide">
        {title}
      </div>
      <div className="text-[10px] text-slate-500 mb-2">{hint}</div>
      <div className="text-xs font-mono text-slate-300 space-y-1">
        {items.length === 0 ? (
          <div className="italic text-slate-600">
            empty — run a case to populate this layer
          </div>
        ) : (
          items
            .slice()
            .reverse()
            .map((it, i) => (
              <div
                key={i}
                className="p-1.5 bg-slate-950/80 rounded border border-slate-800 break-all"
              >
                {String(JSON.stringify(it)).slice(0, 200)}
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
        {panel("Sensory", sensory, "raw observation of the current case")}
        {panel("Short-term", short, "working memory for the active loop")}
        <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl p-3">
          <div className="text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wide">
            Episodic
          </div>
          <div className="text-[10px] text-slate-500 mb-2">
            past runs reused across cases (highlighted when used)
          </div>
          <div className="text-xs font-mono text-slate-300 space-y-1">
            {episodic.length === 0 ? (
              <div className="italic text-slate-600">
                empty — run a second case to see reuse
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
                      className={`p-1.5 rounded border break-all ${
                        wasUsed
                          ? "bg-amber-950/40 border-amber-500/40 text-amber-100"
                          : "bg-slate-950/80 border-slate-800"
                      }`}
                    >
                      {String(JSON.stringify(it)).slice(0, 200)}{" "}
                      {wasUsed && <span className="text-amber-400">&lt;used&gt;</span>}
                    </div>
                  );
                })
            )}
          </div>
        </div>
      </div>
      <div className="text-[11px] text-slate-500 font-mono">
        used entries: {used.length ? used.join(", ") : "none yet"}
      </div>
    </div>
  );
}
