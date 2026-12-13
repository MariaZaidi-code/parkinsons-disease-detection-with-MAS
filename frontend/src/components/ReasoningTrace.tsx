import { type TraceEntry } from "../types";

type ReasoningTraceProps = { trace: TraceEntry[] };

const icon = (kind: string) => {
  if (kind === "cot_step") return "↳";
  if (kind === "vote") return "🗳";
  if (kind === "critic") return "🔍";
  if (kind === "revision") return "↩";
  if (kind.startsWith("react")) return "⟳";
  if (kind === "tot_branch") return "🌿";
  return "•";
};

export default function ReasoningTrace({ trace }: ReasoningTraceProps) {
  return (
    <div className="bg-white border border-gray-200 rounded p-3">
      <div className="text-xs font-semibold text-gray-600 mb-2 uppercase tracking-wide">Reasoning trace</div>
      <div className="space-y-2">
        {trace.length === 0 ? (
          <div className="text-gray-400 italic text-xs">No trace entries.</div>
        ) : (
          trace.map((t, i) => (
            <div key={i} className="p-2 bg-gray-50 rounded border border-gray-100 text-xs">
              <div className="flex justify-between mb-1">
                <span className="font-bold text-indigo-600">{t.kind}</span>
                <span className="text-gray-400">{icon(t.kind)}</span>
              </div>
              <div className="text-gray-800 break-all whitespace-pre-wrap">{t.text}</div>
              {t.data && (
                <div className="mt-1 text-[10px] text-gray-500 font-mono break-all">{JSON.stringify(t.data)}</div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
