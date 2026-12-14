import { useEffect, useState } from "react";
import { toPlainWords } from "../plain";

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
    s === "done" ? "bg-emerald-500" : s === "active" ? "bg-amber-500" : "bg-slate-300";
  const statusWord = (s: string) =>
    s === "done" ? "Done" : s === "active" ? "In progress" : "Not yet";

  return (
    <div className="bg-white border border-slate-200 shadow-sm rounded-xl">
      <button
        onClick={() => setCollapsed((c) => !c)}
        className="w-full flex items-center justify-between px-4 py-3 text-left"
        aria-expanded={!collapsed}
      >
        <span className="text-sm font-semibold text-slate-900">
          Requirement tracker
        </span>
        <span className="text-xs font-medium text-teal-700">{collapsed ? "Show" : "Hide"}</span>
      </button>
      {!collapsed && (
        <div className="px-4 pb-4 space-y-1.5">
          {error && <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">{error}</div>}
          {items.length === 0 && !error && (
            <div className="text-xs text-slate-400">
              No tracker data yet — run a case to see progress here.
            </div>
          )}
          {items.map((it) => (
            <div key={it.item} className="border border-slate-200 rounded-lg overflow-hidden">
              <button
                onClick={() => setOpen(open === it.item ? null : it.item)}
                className="w-full flex items-center gap-2.5 px-3 py-2.5 text-left hover:bg-slate-50 transition"
                aria-expanded={open === it.item}
              >
                <span className={`inline-block w-2.5 h-2.5 rounded-full shrink-0 ${dot(it.status)}`} />
                <span className="flex-1 text-[13px] font-medium text-slate-800">{it.item}</span>
                {it.is_stub && (
                  <span className="text-[11px] px-2 py-0.5 rounded-full bg-amber-50 border border-amber-200 text-amber-800">
                    Placeholder
                  </span>
                )}
                <span className="text-[11px] text-slate-400">{statusWord(it.status)}</span>
              </button>
              {open === it.item && it.last_event && (
                <div className="px-3 pb-3 pt-2 text-xs text-slate-600 space-y-1 border-t border-slate-100 bg-slate-50 leading-relaxed">
                  <div>{toPlainWords(it.last_event.detail)}</div>
                  {it.stop_reason && (
                    <div className="text-slate-500">Finished: {toPlainWords(it.stop_reason)}</div>
                  )}
                </div>
              )}
              {open === it.item && !it.last_event && (
                <div className="px-3 pb-3 pt-2 text-xs text-slate-400 border-t border-slate-100 bg-slate-50">
                  Nothing yet for this item.
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
