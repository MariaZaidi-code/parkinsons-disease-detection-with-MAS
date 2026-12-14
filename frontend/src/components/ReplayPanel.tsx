import { useEffect, useState } from "react";
import { RefreshCw, FileText, AlertTriangle } from "lucide-react";
import { getSessions, getSessionReport } from "../api";
import type { SessionItem } from "../types";

/**
 * Replay view: lists the reflection reports that exist under reports/ and
 * shows the selected one. Reports are written by the reporter agent
 * (log-only, no LLM) — generate one for the selected case with the button.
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
      setErr(`Could not load report for session "${id}".`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rounded-xl bg-white border border-slate-200 shadow-sm p-5">
      <div className="flex items-center justify-between mb-3">
        <span className="text-sm font-semibold text-slate-900 flex items-center gap-2">
          <FileText className="w-4 h-4 text-slate-400" /> Past reports
        </span>
        <button
          onClick={load}
          className="flex items-center gap-1.5 text-xs font-medium px-2.5 py-1.5 rounded-lg bg-white border border-slate-300 text-slate-600 hover:bg-slate-50 transition"
          title="Refresh session list"
        >
          <RefreshCw className="w-3 h-3" /> Refresh
        </button>
      </div>

      {sessions.length === 0 && !err && (
        <div className="text-sm text-slate-500 leading-relaxed">
          No saved reports yet. Run a case and open its summary report —
          it will appear here so you can replay it later.
        </div>
      )}

      {sessions.length > 0 && (
        <div className="flex flex-wrap gap-2 mb-3">
          {sessions.map((s) => (
            <button
              key={s.session_id}
              onClick={() => open(s.session_id)}
              disabled={busy}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition disabled:opacity-50 border ${
                selected === s.session_id
                  ? "bg-teal-700 text-white border-teal-700"
                  : "bg-white text-slate-600 border-slate-300 hover:border-slate-400"
              }`}
              title={new Date(s.mtime * 1000).toLocaleString()}
            >
              {s.session_id}
            </button>
          ))}
        </div>
      )}

      {busy && <div className="text-xs text-slate-500">Loading report…</div>}
      {err && (
        <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2 flex items-center gap-1.5">
          <AlertTriangle className="w-3.5 h-3.5" /> {err}
        </div>
      )}
      {!busy && content && (
        <pre className="text-[13px] text-slate-700 bg-slate-50 border border-slate-200 rounded-lg p-4 overflow-auto max-h-96 leading-relaxed whitespace-pre-wrap break-words">
          {content}
        </pre>
      )}
    </div>
  );
}
