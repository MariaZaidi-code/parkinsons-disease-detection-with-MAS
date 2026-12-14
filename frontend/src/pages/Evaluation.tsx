import { useState, useEffect } from "react";
import { getResults } from "../api";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import type { EvalRow } from "../types";

const COLS = [
  "Method",
  "Impl.",
  "Accuracy",
  "Bal. Acc.",
  "PD Recall",
  "F1",
  "Consistency",
  "Time (s)",
  "Steps",
  "LLM calls",
  "Halluc.",
  "Fallback",
] as const;

const tooltipStyle = {
  backgroundColor: "#FFFFFF",
  border: "1px solid #E2E8F0",
  borderRadius: 8,
  color: "#334155",
  fontSize: 12,
  boxShadow: "0 4px 12px rgba(15, 23, 42, 0.08)",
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
        if (!d.csv) setError("results/results.csv not found — run: python -m app.eval.run_eval");
      })
      .catch(() => setError("Backend unreachable — start uvicorn on :8000"))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="py-10 text-center text-sm text-slate-500">
        Loading evaluation…
      </div>
    );
  }

  return (
    <div className="space-y-4 max-w-6xl mx-auto">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Evaluation</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            How each reasoning approach performed on held-out cases.
          </p>
        </div>
        <div className="flex items-center gap-2 text-[11px]">
          {meta && (
            <span className="px-2.5 py-1 rounded-full bg-white border border-slate-200 text-slate-600">
              {meta.mode === "real" ? "Live AI" : "Practice mode"} · {meta.n_cases} cases ×{" "}
              {meta.repeats} repeats ·{" "}
              {Array.isArray(meta.subjects) ? meta.subjects.length : meta.subjects ?? "?"} held-out subjects
            </span>
          )}
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-xs text-rose-700">
          {error}
        </div>
      )}

      {rows.length === 0 && !error && (
        <div className="p-6 rounded-xl bg-white border border-dashed border-slate-300 text-sm text-slate-500">
          No evaluation data yet — run the evaluation to generate it.
        </div>
      )}

      {rows.length > 0 && (
        <>
          <div className="rounded-xl bg-white border border-slate-200 shadow-sm overflow-x-auto">
            <table className="w-full text-[13px]">
              <thead>
                <tr className="bg-slate-50 text-slate-500 border-b border-slate-200">
                  {COLS.map((h) => (
                    <th key={h} className="px-3.5 py-2.5 text-left font-medium whitespace-nowrap">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.method} className="border-b border-slate-100 hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-medium text-slate-800 whitespace-nowrap">{r.method}</td>
                    <td className="px-3.5 py-2.5 text-slate-500">{r.implementation ?? "—"}</td>
                    <td className="px-3.5 py-2.5 font-semibold text-slate-800">{r.accuracy}</td>
                    <td className="px-3.5 py-2.5 text-slate-600">{r.balanced_accuracy}</td>
                    <td className="px-3.5 py-2.5 text-slate-600">{r.pd_recall}</td>
                    <td className="px-3.5 py-2.5 text-slate-600">{r.f1}</td>
                    <td className="px-3.5 py-2.5 text-slate-600">{r.consistency}</td>
                    <td className="px-3.5 py-2.5 text-slate-500">{r.execution_time_s}</td>
                    <td className="px-3.5 py-2.5 text-slate-500">{r.reasoning_steps}</td>
                    <td className="px-3.5 py-2.5 text-slate-500">{r.llm_calls}</td>
                    <td className="px-3.5 py-2.5 text-slate-600">{r.hallucination_rate}</td>
                    <td className="px-3.5 py-2.5">
                      <span
                        className={
                          Number(r.fallback_rate) > 0
                            ? "text-amber-700"
                            : "text-emerald-700"
                        }
                        title="Share of cases answered by the deterministic fallback instead of the LLM"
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
                { title: "Accuracy", key: "accuracy", fill: "#0F766E" },
                { title: "F1 score", key: "f1", fill: "#059669" },
                { title: "Fallback rate", key: "fallback_rate", fill: "#D97706" },
              ] as const
            ).map((chart) => (
              <div key={chart.key} className="bg-white border border-slate-200 shadow-sm rounded-xl p-4">
                <div className="text-sm font-medium text-slate-700 mb-2">
                  {chart.title}
                </div>
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={rows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="method" tick={{ fontSize: 10, fill: "#64748b" }} interval={0} angle={-30} textAnchor="end" height={60} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#64748b" }} />
                    <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(15,118,110,0.06)" }} />
                    <Bar dataKey={chart.key as any} fill={chart.fill} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ))}
          </div>
        </>
      )}

      {interp && (
        <div className="rounded-xl bg-white border border-slate-200 shadow-sm p-5">
          <div className="text-sm font-semibold text-slate-900 mb-2">
            Interpretation
          </div>
          <pre className="text-[13px] text-slate-600 bg-slate-50 border border-slate-200 rounded-lg p-4 overflow-auto max-h-80 leading-relaxed whitespace-pre-wrap break-words">
            {interp}
          </pre>
        </div>
      )}

      {md && (
        <div className="rounded-xl bg-white border border-slate-200 shadow-sm p-5">
          <div className="text-sm font-semibold text-slate-900 mb-2">
            Detailed results
          </div>
          <pre className="text-[13px] text-slate-600 bg-slate-50 border border-slate-200 rounded-lg p-4 overflow-auto max-h-64 leading-relaxed whitespace-pre-wrap break-words">
            {md}
          </pre>
        </div>
      )}
    </div>
  );
}
