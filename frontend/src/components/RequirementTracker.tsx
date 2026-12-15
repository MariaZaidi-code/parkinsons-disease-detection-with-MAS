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
  if (!r.ok) throw new Error("tracker unavailable");
  const d = await r.json();
  return d.items ?? [];
}

const ITEM_LABELS: Record<string, string> = {
  "Communication (3 mechanisms)": "How the helpers talk to each other",
  Coordination: "Who does what, and when",
  Observation: "Noticing details in the voice",
  Reasoning: "Working through the answer step by step",
  Loops: "Double-checking until the answer is solid",
  Adaptation: "Learning from earlier checks",
  "Memory (sensory, short-term, episodic)": "Remembering past checks",
  Reflection: "Reviewing the answer before sharing",
  "Hallucination guard": "Making sure the answer is backed by evidence",
  RAG: "Finding relevant notes",
};

const STATUS_LABELS: Record<string, string> = {
  idle: "Not started",
  active: "In progress",
  done: "Done",
};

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

  const plainDetail = (detail: string): string => {
    // Turn technical event details into plain English.
    const d = detail.toLowerCase();
    if (d.includes('observe')) return "The Listener observed the voice recording.";
    if (d.includes('coordinat') || d.includes('assign')) return "Helpers agreed on who handles which step.";
    if (d.includes('reason') || d.includes('tot') || d.includes('react')) return "The Decision Maker worked through the possibilities.";
    if (d.includes('critic') || d.includes('review')) return "The Checker reviewed the answer for mistakes.";
    if (d.includes('revise')) return "The team revised the answer after the Checker's feedback.";
    if (d.includes('memory') || d.includes('remember')) return "The team recalled a similar past check.";
    if (d.includes('rag') || d.includes('retriev')) return "The team found relevant notes from the project knowledge.";
    if (d.includes('stop') || d.includes('final')) return "The team reached a final answer.";
    if (d.includes('adapt') || d.includes('policy')) return "The team updated its approach based on what it learned.";
    return detail;
  };

  return (
    <div className="bg-[#0E1422] border border-slate-800/90 rounded-xl">
      <button
        onClick={() => setCollapsed((c) => !c)}
        className="w-full flex items-center justify-between px-3 py-2 text-left"
        aria-expanded={!collapsed}
      >
        <span className="text-xs font-semibold text-slate-400 uppercase tracking-wide">
          Requirement checks
        </span>
        <span className="text-xs text-slate-500">{collapsed ? "Show" : "Hide"}</span>
      </button>
      {!collapsed && (
        <div className="px-3 pb-3 space-y-1">
          {error && <div className="text-xs text-rose-300">{error}</div>}
          {items.length === 0 && !error && (
            <div className="text-xs text-slate-600 italic">
              No check data yet — run a check to see how the helpers worked together.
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
                <span className="flex-1 text-xs font-medium text-slate-300">{ITEM_LABELS[it.item] ?? it.item}</span>
                <span className="text-[10px] text-slate-500">{STATUS_LABELS[it.status]}</span>
              </button>
              {open === it.item && it.last_event && (
                <div className="px-2 pb-2 text-[10px] text-slate-400 space-y-0.5 border-t border-slate-800 pt-1">
                  <div>{plainDetail(it.last_event.detail)}</div>
                </div>
              )}
              {open === it.item && !it.last_event && (
                <div className="px-2 pb-2 text-[10px] text-slate-600 italic">
                  No activity yet for this check area.
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
