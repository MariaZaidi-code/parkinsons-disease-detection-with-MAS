import { useEffect, useState } from "react";
import { getMemory } from "../api";

export default function MemoryPanels() {
  const [snap, setSnap] = useState<any>(null);

  useEffect(() => {
    getMemory().then(setSnap).catch(() => {});
  }, []);

  const sensory = snap?.sensory ?? [];
  const short = snap?.short_term ?? [];
  const episodic = snap?.episodic ?? [];
  const used = snap?.used_entries ?? [];

  const panel = (title: string, items: any[]) => (
    <div className="bg-white border border-gray-200 rounded p-3">
      <div className="text-xs font-semibold text-gray-600 mb-2 uppercase tracking-wide">{title}</div>
      <div className="text-xs font-mono text-gray-700 space-y-1">
        {items.length === 0 ? <div className="italic text-gray-400">empty</div> : items.slice().reverse().map((it, i) => (
          <div key={i} className="p-1 bg-gray-50 rounded border border-gray-100">{String(JSON.stringify(it)).slice(0, 160)}</div>
        ))}
      </div>
    </div>
  );

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
      {panel("Sensory", sensory)}
      {panel("Short-term", short)}
      <div className="bg-white border border-gray-200 rounded p-3">
        <div className="text-xs font-semibold text-gray-600 mb-2 uppercase tracking-wide">Episodic</div>
        <div className="text-xs font-mono text-gray-700 space-y-1">
          {episodic.length === 0 ? <div className="italic text-gray-400">empty</div> : episodic.slice().reverse().map((it: any, i: number) => (
            <div key={i} className={`p-1 rounded border ${used.includes(String(i)) ? "bg-amber-50 border-amber-200" : "bg-gray-50 border-gray-100"}`}>
              {String(JSON.stringify(it)).slice(0, 160)} {used.includes(String(i)) ? "<used>" : ""}
            </div>
          ))}
        </div>
      </div>
      <div className="bg-white border border-gray-200 rounded p-3 col-span-3 md:col-span-3">
        <div className="text-xs font-semibold text-gray-600 mb-2 uppercase tracking-wide">Used entries (highlighted in panels)</div>
        <div className="text-xs text-gray-600">{used.length ? used.join(", ") : "none"}</div>
      </div>
    </div>
  );
}
