import { useEffect, useState } from "react";
import { getMemory } from "../api";

export default function MemoryPanels() {
  const [snap, setSnap] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    getMemory()
      .then(setSnap)
      .catch(() => setErr("We could not reach the memory service. Please make sure the checking service is running."));
  }, []);

  const sensory = snap?.sensory ?? [];
  const short = snap?.short_term ?? [];
  const episodic = snap?.episodic ?? [];
  const used = snap?.used_entries ?? [];

  const describeItem = (it: any): string => {
    // Turn raw JSON memory entries into plain English.
    if (typeof it === "string") return it;
    if (it && typeof it === "object") {
      const parts: string[] = [];
      if (it.case_id) parts.push(`case ${it.case_id}`);
      if (it.label) parts.push(`result: ${it.label}`);
      if (it.confidence != null) parts.push(`confidence: ${Math.round(it.confidence * 100)}%`);
      if (it.method) parts.push(`method: ${it.method}`);
      if (it.stop_reason) parts.push(`stopped: ${it.stop_reason}`);
      if (it.memory_used) parts.push(`used memory: ${it.memory_used.join(", ")}`);
      if (parts.length > 0) return parts.join(" · ");
      return JSON.stringify(it).slice(0, 160);
    }
    return String(it).slice(0, 160);
  };

  const panel = (title: string, items: any[], hint: string) => (
    <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl p-3">
      <div className="text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wide">
        {title}
      </div>
      <div className="text-[10px] text-slate-500 mb-2">{hint}</div>
      <div className="text-xs text-slate-300 space-y-1">
        {items.length === 0 ? (
          <div className="italic text-slate-600">
            empty — run a check to fill this layer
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
                {describeItem(it)}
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
        {panel("First impressions", sensory, "what the Listener noticed first")}
        {panel("Working thoughts", short, "thoughts during the check")}
        <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl p-3">
          <div className="text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wide">
            Past checks
          </div>
          <div className="text-[10px] text-slate-500 mb-2">
            earlier checks the team can learn from
          </div>
          <div className="text-xs text-slate-300 space-y-1">
            {episodic.length === 0 ? (
              <div className="italic text-slate-600">
                empty — run a second check to see reuse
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
                      {describeItem(it)}{" "}
                      {wasUsed && <span className="text-amber-400">(this check used it)</span>}
                    </div>
                  );
                })
            )}
          </div>
        </div>
      </div>
      <div className="text-[11px] text-slate-500">
        Past checks reused: {used.length ? used.length.toString() : "none yet"}
      </div>
    </div>
  );
}
