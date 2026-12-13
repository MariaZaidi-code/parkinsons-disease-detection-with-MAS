import { useState, useEffect, useRef } from "react";
import { getCases, getMethods, runCase, stopCase, type CaseItem } from "../api";
import MessageLog from "../components/MessageLog";
import MemoryPanels from "../components/MemoryPanels";
import ReasoningTrace from "../components/ReasoningTrace";
import ResultCard from "../components/ResultCard";
import RequirementTracker from "../components/RequirementTracker";

export default function PageRun({ messages, eventTick = 0 }: { messages: any[]; eventTick?: number }) {
  const [cases, setCases] = useState<CaseItem[]>([]);
  const [methods, setMethods] = useState<string[]>([]);
  const [selected, setSelected] = useState<string>("");
  const [method, setMethod] = useState("ml_only");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<Record<string, string>>({});
  const esRef = useRef<any>(null);

  useEffect(() => {
    (async () => {
      try {
        const c = await getCases();
        setCases(c.cases);
        if (c.cases.length && !selected) setSelected(c.cases[0]?.case_id ?? "");
      } catch { setError("Failed to load cases"); }
      try {
        const m = await getMethods();
        setMethods(m.methods);
      } catch { setError("Failed to load methods"); }
    })();
  }, [selected]);

  useEffect(() => {
    if (!running) return;
    const es = new EventSource("/api/stream");
    es.onmessage = (e) => {
      try {
        const ev = JSON.parse(e.data);
        if (ev.sender) setStatus((s) => ({ ...s, [ev.sender]: ev.type }));
      } catch {}
    };
    esRef.current = es;
    return () => es.close();
  }, [running]);

  const handleStart = async () => {
    if (!selected) return;
    setRunning(true);
    setError(null);
    setResult(null);
    setStatus({});
    try {
      const res = await runCase({ case_id: selected, method });
      setResult(res);
    } catch (e: any) {
      setError(e.message || "run failed");
    } finally {
      setRunning(false);
    }
  };

  const handleStop = async () => {
    try { await stopCase(); } catch {}
    setRunning(false);
    setStatus({});
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div className="lg:col-span-4 space-y-4">
        <div className="bg-white border border-gray-200 rounded p-4">
          <div className="font-semibold text-gray-800 mb-3">Case picker</div>
          <select
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
            className="w-full border border-gray-300 rounded px-3 py-2 text-sm bg-white"
          >
            {cases.map((c) => (
              <option key={c.case_id} value={c.case_id}>
                {c.subject_id} / {c.recording_id} · {c.label}
              </option>
            ))}
          </select>
        </div>
        <div className="bg-white border border-gray-200 rounded p-4">
          <div className="font-semibold text-gray-800 mb-3">Method picker</div>
          <div className="grid grid-cols-2 gap-2">
            {methods.map((m) => (
              <button
                key={m}
                onClick={() => setMethod(m)}
                className={`border rounded px-3 py-2 text-sm transition ${
                  method === m ? "bg-indigo-600 border-indigo-600 text-white" : "border-gray-300 text-gray-600 hover:bg-gray-50"
                }`}
              >
                {m}{method === m ? " · selected" : ""}
              </button>
            ))}
          </div>
        </div>
        <div className="flex gap-2">
          <button
            onClick={handleStart}
            disabled={running || !selected}
            className={`flex-1 py-2.5 rounded font-semibold transition disabled:opacity-50 ${
              running ? "bg-gray-300" : "bg-indigo-600 text-white hover:bg-indigo-700"
            }`}
          >
            {running ? "Running…" : "Start"}
          </button>
          <button
            onClick={handleStop}
            disabled={!running}
            className={`flex-1 py-2.5 rounded font-semibold transition disabled:opacity-50 ${
              !running ? "bg-gray-300" : "bg-red-600 text-white hover:bg-red-700"
            }`}
          >
            Stop
          </button>
        </div>
        <div className="bg-white border border-gray-200 rounded p-4">
          <div className="font-semibold text-gray-800 mb-2">Agent status</div>
          <div className="text-xs space-y-1">
            {["data", "ml", "diagnosis", "critic", "reporter"].map((a) => (
              <div key={a} className="flex justify-between">
                <span className="text-gray-600">{a}</span>
                <span className={`text-xs font-mono ${status[a] ? "text-green-600" : "text-gray-400"}`}>
                  {status[a] || "idle"}
                </span>
              </div>
            ))}
          </div>
        </div>
        <RequirementTracker refreshToken={eventTick} />
        {error && <div className="bg-red-50 border border-red-200 rounded p-3 text-sm text-red-800">{error}</div>}
      </div>

      <div className="lg:col-span-8 space-y-4">
        {result ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="bg-white border border-gray-200 rounded p-4">
              <ResultCard result={result.result ?? result} />
            </div>
            <div className="bg-white border border-gray-200 rounded p-4">
              <ReasoningTrace trace={(result.result ?? result).trace ?? []} />
            </div>
          </div>
        ) : (
          <div className="bg-gray-100 rounded p-8 text-center text-gray-500">Select a case and method, then press Start.</div>
        )}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 h-[420px]">
          <div className="bg-white border border-gray-200 rounded flex flex-col">
            <MessageLog messages={messages} />
          </div>
          <MemoryPanels />
        </div>
      </div>
    </div>
  );
}
