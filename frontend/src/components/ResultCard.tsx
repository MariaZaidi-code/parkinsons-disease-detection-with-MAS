export default function ResultCard({ result }: { result: any }) {
  const labelColor = result.label === "PD" ? "bg-red-50 border-red-200 text-red-800" : "bg-green-50 border-green-200 text-green-800";
  return (
    <div className="bg-white border border-gray-200 rounded-lg p-4">
      <div className="flex items-center justify-between mb-2">
        <span className="font-bold text-gray-800">Result</span>
        <span className={`px-2 py-0.5 rounded text-xs font-bold ${labelColor}`}>{result.label}</span>
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs mb-2">
        <div><div className="text-gray-500">Confidence</div><div className="font-mono">{result.confidence?.toFixed?.(3) ?? "-"}</div></div>
        <div><div className="text-gray-500">Steps</div><div className="font-mono">{result.steps ?? "-"}</div></div>
        <div><div className="text-gray-500">LLM calls</div><div className="font-mono">{result.calls ?? "-"}</div></div>
        <div><div className="text-gray-500">Tokens</div><div className="font-mono">{result.tokens ?? "-"}</div></div>
      </div>
      <div className="mb-2"><div className="text-gray-500 text-xs">Stop reason</div><div className="font-mono text-gray-700">{result.stop_reason ?? "-"}</div></div>
      <div className="mb-2"><div className="text-gray-500 text-xs">Revisions</div><div className="font-mono text-gray-700">{result.revisions ?? "-"}</div></div>
      {result.hallucinations && result.hallucinations.length > 0 && (
        <div className="bg-amber-50 border border-amber-200 rounded p-2 text-xs">
          <div className="font-semibold text-amber-800 mb-1">Hallucination warnings</div>
          <ul className="list-disc list-inside text-amber-700">{result.hallucinations.map((h: string, i: number) => <li key={i}>{h}</li>)}</ul>
        </div>
      )}
      <div className="mt-2"><div className="text-gray-500 text-xs">Cited values</div>
        <div className="font-mono text-xs text-gray-700 break-all">{JSON.stringify(result.cited_values ?? {})}</div>
      </div>
    </div>
  );
}
