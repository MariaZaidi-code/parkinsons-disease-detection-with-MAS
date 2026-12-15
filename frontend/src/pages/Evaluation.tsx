import { useState, useEffect } from "react";
import { getResults } from "../api";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import type { EvalRow } from "../types";

const COLS = [
  "Method",
  "Accuracy",
  "Bal. Acc.",
  "PD Recall",
  "F1",
  "Consistency",
  "Fallback",
] as const;

const METHOD_LABELS: Record<string, string> = {
  io: "Direct answer",
  zero_shot_cot: "Step-by-step thinking",
  few_shot: "Learning from examples",
  few_shot_cot: "Examples + step-by-step",
  self_consistency: "Many answers, pick the best",
  ml_only: "Pattern match only",
  tot: "Explore different possibilities",
  react: "Think and check",
  tot_react: "Explore + think and check",
  react_reflection: "Think, check, and revise",
};

const tooltipStyle = {
  backgroundColor: "#0E1422",
  border: "1px solid #334155",
  borderRadius: 8,
  color: "#e2e8f0",
  fontSize: 11,
};

export default function PageEvaluation() {
  const [rows, setRows] = useState<EvalRow[]>([]);
  const [md, setMd] = useState("");
  const [interp, setInterp] = useState("");
  const [meta, setMeta] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getResults()
      .then((d: any) => {
        setRows(d.csv ?? []);
        setMd(d.md ?? "");
        setInterp(d.interpretation ?? "");
        setMeta(d.meta ?? null);
        if (!d.csv) setError("No check results found yet. Run the evaluation to see how each method scored.");
      })
      .catch(() => setError("We could not reach the results service. Please make sure the checking service is running."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="py-10 text-center text-sm text-slate-500">
        Loading results…
      </div>
    );
  }

  return (
    <div className="space-y-4 max-w-6xl mx-auto">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <h2 className="text-lg font-bold text-white">How each check method scored</h2>
        <div className="flex items-center gap-2 text-[11px]">
          {meta && (
            <span className="px-2 py-1 rounded bg-slate-900 border border-slate-700 text-slate-300">
              {meta.mode === "real" ? "Live AI" : "Sample answers"} · {meta.n_cases} recordings
            </span>
          )}
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-500/40 text-xs text-rose-200">
          {error}
        </div>
      )}

      {rows.length === 0 && !error && (
        <div className="p-6 rounded-xl border border-dashed border-slate-700 text-sm text-slate-500">
          No results yet — run the check evaluation to see how each method scored.
        </div>
      )}

      {rows.length > 0 && (
        <>
          <div className="rounded-xl bg-[#0E1422] border border-slate-800/90 overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-slate-400 border-b border-slate-800">
                  {COLS.map((h) => (
                    <th key={h} className="px-3 py-2 text-left font-medium whitespace-nowrap">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.method} className="border-b border-slate-800/60 hover:bg-slate-900/40">
                    <td className="px-3 py-2 text-slate-200 whitespace-nowrap">{METHOD_LABELS[r.method] ?? r.method}</td>
                    <td className="px-3 py-2 font-mono text-cyan-300">{r.accuracy}</td>
                    <td className="px-3 py-2 font-mono text-slate-300">{r.balanced_accuracy}</td>
                    <td className="px-3 py-2 font-mono text-slate-300">{r.pd_recall}</td>
                    <td className="px-3 py-2 font-mono text-slate-300">{r.f1}</td>
                    <td className="px-3 py-2 font-mono text-slate-300">{r.consistency}</td>
                    <td className="px-3 py-2 font-mono">
                      <span
                        className={
                          Number(r.fallback_rate) > 0
                            ? "text-amber-300"
                            : "text-emerald-300"
                        }
                        title="Share of checks answered by a backup helper instead of the live AI"
                      >
                        {r.fallback_rate ?? "—"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {(
              [
                { title: "Accuracy", key: "accuracy", fill: "#22d3ee" },
                { title: "F1 score", key: "f1", fill: "#34d399" },
                { title: "Backup helper use", key: "fallback_rate", fill: "#fbbf24" },
              ] as const
            ).map((chart) => (
              <div key={chart.key} className="bg-[#0E1422] border border-slate-800/90 rounded-xl p-4">
                <div className="text-xs font-semibold text-slate-400 mb-2 uppercase tracking-wide">
                  {chart.title}
                </div>
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={rows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                    <XAxis dataKey="method" tick={{ fontSize: 9, fill: "#64748b" }} interval={0} angle={-30} textAnchor="end" height={60} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
                    <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(148,163,184,0.08)" }} />
                    <Bar dataKey={chart.key as any} fill={chart.fill} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ))}
          </div>
        </>
      )}

          {interp && (
            <div className="rounded-xl bg-[#0E1422] border border-slate-800/90 p-4">
              <div className="text-xs font-semibold text-slate-400 mb-2 uppercase tracking-wide">
                What the results mean
              </div>
              <div className="text-xs text-slate-300 overflow-auto max-h-80 leading-relaxed whitespace-pre-wrap break-words">
                {interp}
              </div>
            </div>
          )}

          {md && (
            <div className="rounded-xl bg-[#0E1422] border border-slate-800/90 p-4">
              <div className="text-xs font-semibold text-slate-400 mb-2 uppercase tracking-wide">
                Full results notes
              </div>
              <div className="text-xs text-slate-300 overflow-auto max-h-64 leading-relaxed whitespace-pre-wrap break-words">
                {md}
              </div>
            </div>
          )}
    </div>
  );
}
