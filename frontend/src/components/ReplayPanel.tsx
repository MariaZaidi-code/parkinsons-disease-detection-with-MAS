import { useEffect, useState } from "react";
import { RefreshCw, FileText, AlertTriangle } from "lucide-react";
import { getSessions, getSessionReport } from "../api";
import type { SessionItem } from "../types";

/**
 * Replay view: lists the reports from earlier checks and shows the selected one.
 * Reports are written from the recorded logs only (no AI generation).
 */
export default function ReplayPanel() {
  const [sessions, setSessions] = useState<SessionItem[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [content, setContent] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const load = () => {
    getSessions()
      .then((d) => setSessions(d.sessions ?? []))
      .catch(() => setSessions([]));
  };

  useEffect(load, []);

  const open = async (id: string) => {
    setSelected(id);
    setBusy(true);
    setErr(null);
    setContent("");
    try {
      const r = await getSessionReport(id);
      setContent(r.content);
    } catch {
      setErr(`We could not load the report for session "${id}".`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rounded-xl bg-[#0E1422] border border-slate-800/90 p-4">
      <div className="flex items-center justify-between mb-3">
        <span className="text-[11px] font-bold tracking-wider text-slate-400 uppercase flex items-center gap-2">
          <FileText className="w-3.5 h-3.5" /> Earlier check reports
        </span>
        <button
          onClick={load}
          className="flex items-center gap-1.5 text-[11px] px-2 py-1 rounded bg-slate-900 border border-slate-700 text-slate-300 hover:border-cyan-400/50 transition"
          title="Refresh list"
        >
          <RefreshCw className="w-3 h-3" /> Refresh
        </button>
      </div>

      {sessions.length === 0 && !err && (
        <div className="text-xs text-slate-500 leading-relaxed">
          No reports yet. Reports are written from the recorded logs after a check
          finishes. They then appear here for replay.
        </div>
      )}

      {sessions.length > 0 && (
        <div className="flex flex-wrap gap-2 mb-3">
          {sessions.map((s) => (
            <button
              key={s.session_id}
              onClick={() => open(s.session_id)}
              disabled={busy}
              className={`px-2.5 py-1 rounded text-[11px] transition disabled:opacity-50 ${
                selected === s.session_id
                  ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/50"
                  : "bg-slate-950 text-slate-300 border border-slate-700 hover:border-slate-500"
              }`}
              title={new Date(s.mtime * 1000).toLocaleString()}
            >
              Check {s.session_id.split('::').pop() ?? s.session_id}
            </button>
          ))}
        </div>
      )}

      {busy && <div className="text-xs text-slate-500">Loading report…</div>}
      {err && (
        <div className="text-xs text-rose-300 flex items-center gap-1.5">
          <AlertTriangle className="w-3.5 h-3.5" /> {err}
        </div>
      )}
      {!busy && content && (
        <div className="text-xs text-slate-300 bg-slate-950/80 border border-slate-800 rounded-lg p-3 overflow-auto max-h-96 leading-relaxed whitespace-pre-wrap break-words">
          {content}
        </div>
      )}
    </div>
  );
}
