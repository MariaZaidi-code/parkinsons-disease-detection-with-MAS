import { useEffect, useState } from "react";

export type TrackerItem = {
  item: string;
  status: "idle" | "active" | "done";
  count: number;
  last_event: { id: string; tag: string; agent: string; where: string; detail: string } | null;
  is_stub: boolean;
  mechanisms?: string[];
  step?: { current: number; max: number } | null;
  stop_reason?: string | null;
};

type Props = { refreshToken: number };

async function fetchTracker(): Promise<TrackerItem[]> {
  const r = await fetch("/api/tracker");
  if (!r.ok) throw new Error(`tracker ${r.status}`);
  const d = await r.json();
  return d.items ?? [];
}

export default function RequirementTracker({ refreshToken }: Props) {
  const [items, setItems] = useState<TrackerItem[]>([]);
  const [open, setOpen] = useState<string | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    fetchTracker()
      .then(setItems)
      .catch((e) => setError(e.message));
  };

  useEffect(load, [refreshToken]);

  const dot = (s: string) =>
    s === "done" ? "bg-emerald-400" : s === "active" ? "bg-amber-400" : "bg-slate-600";

  return (
    <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl">
      <button
        onClick={() => setCollapsed((c) => !c)}
        className="w-full flex items-center justify-between px-3 py-2 text-left"
        aria-expanded={!collapsed}
      >
        <span className="text-xs font-semibold text-slate-400 uppercase tracking-wide">
          Requirement tracker
        </span>
        <span className="text-xs text-slate-500">{collapsed ? "Show" : "Hide"}</span>
      </button>
      {!collapsed && (
        <div className="px-3 pb-3 space-y-1">
          {error && <div className="text-xs text-rose-300">{error}</div>}
          {items.length === 0 && !error && (
            <div className="text-xs text-slate-600 italic">
              No tracker data yet — run a case to emit events.
            </div>
          )}
          {items.map((it) => (
            <div key={it.item} className="border border-slate-800 rounded-lg overflow-hidden">
              <button
                onClick={() => setOpen(open === it.item ? null : it.item)}
                className="w-full flex items-center gap-2 px-2 py-1.5 text-left hover:bg-slate-900/60 transition"
                aria-expanded={open === it.item}
              >
                <span className={`inline-block w-2 h-2 rounded-full shrink-0 ${dot(it.status)}`} />
                <span className="flex-1 text-xs font-medium text-slate-300">{it.item}</span>
                {it.is_stub && (
                  <span className="text-[10px] px-1 py-0.5 rounded bg-amber-950 border border-amber-500/50 text-amber-300 font-bold">
                    stub
                  </span>
                )}
                <span className="text-[10px] text-slate-500 font-mono">{it.count}</span>
                {it.step && (
                  <span className="text-[10px] text-slate-400 font-mono">
                    {it.step.current}/{it.step.max}
                  </span>
                )}
                {it.stop_reason && (
                  <span className="text-[10px] text-cyan-400 font-mono">
                    {it.stop_reason}
                  </span>
                )}
              </button>
              {open === it.item && it.last_event && (
                <div className="px-2 pb-2 text-[10px] font-mono text-slate-400 space-y-0.5 border-t border-slate-800 pt-1">
                  <div>tag: <span className="text-slate-200">{it.last_event.tag}</span></div>
                  <div>agent: {it.last_event.agent}</div>
                  <div>where: {it.last_event.where}</div>
                  <div className="break-all">detail: {it.last_event.detail}</div>
                </div>
              )}
              {open === it.item && !it.last_event && (
                <div className="px-2 pb-2 text-[10px] text-slate-600 italic">
                  No events yet for this item.
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
