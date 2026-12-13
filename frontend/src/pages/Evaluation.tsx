import { useState, useEffect } from "react";
import { getResults } from "../api";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import type { EvalRow } from "../types";

export default function PageEvaluation() {
  const [rows, setRows] = useState<EvalRow[]>([]);
  const [md, setMd] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getResults()
      .then((d: any) => {
        setRows(d.csv ?? []);
        setMd(d.md ?? "");
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="py-8 text-center text-gray-500">Loading evaluation…</div>;

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="text-xl font-bold text-gray-800">Evaluation</h2>
        <span className="text-xs bg-gray-100 text-gray-600 px-2 py-1 rounded">rows from results/results.csv</span>
      </div>
      <div className="bg-white border border-gray-200 rounded overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-gray-50 text-gray-600 border-b">
              {["Method", "Stub", "Accuracy", "Bal. Acc.", "PD Recall", "F1", "Consistency", "Time (s)", "Steps", "LLM calls", "Hallucination"].map((h) => (
                <th key={h} className="px-3 py-2 text-left font-medium">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.method} className="border-b">
                <td className="px-3 py-2 font-mono">{r.method}</td>
                <td className="px-3 py-2">{r.stub === "stub" ? <span className="text-amber-600 font-bold">stub</span> : "real"}</td>
                <td className="px-3 py-2">{r.accuracy}</td>
                <td className="px-3 py-2">{r.balanced_accuracy}</td>
                <td className="px-3 py-2">{r.pd_recall}</td>
                <td className="px-3 py-2">{r.f1}</td>
                <td className="px-3 py-2">{r.consistency}</td>
                <td className="px-3 py-2 font-mono">{r.execution_time_s}</td>
                <td className="px-3 py-2 font-mono">{r.reasoning_steps}</td>
                <td className="px-3 py-2 font-mono">{r.llm_calls}</td>
                <td className="px-3 py-2">{r.hallucination_rate}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-white border border-gray-200 rounded p-4">
          <div className="text-xs font-semibold text-gray-600 mb-2">Accuracy</div>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={rows}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="method" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Bar dataKey="accuracy" fill="#4f46e5" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="bg-white border border-gray-200 rounded p-4">
          <div className="text-xs font-semibold text-gray-600 mb-2">F1</div>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={rows}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="method" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Bar dataKey="f1" fill="#10b981" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="bg-white border border-gray-200 rounded p-4">
          <div className="text-xs font-semibold text-gray-600 mb-2">Execution time (s)</div>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={rows}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="method" tick={{ fontSize: 10 }} />
              <Tooltip />
              <Bar dataKey="execution_time_s" fill="#f59e0b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="bg-white border border-gray-200 rounded p-4">
        <div className="text-xs font-semibold text-gray-600 mb-2">results.md</div>
        <pre className="text-xs text-gray-700 overflow-auto max-h-64 break-all">{md}</pre>
      </div>
    </div>
  );
}
