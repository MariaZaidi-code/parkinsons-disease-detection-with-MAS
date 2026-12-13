import { useState } from "react";
import { getReport } from "../api";

export default function PageReport() {
  const [session, setSession] = useState("sess1");
  const [content, setContent] = useState("");
  const [loading, setLoading] = useState(false);

  const handleFetch = async () => {
    setLoading(true);
    try {
      const d = await getReport(session);
      setContent(d.content ?? "");
    } catch {
      setContent("Report not found.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex gap-2">
        <input
          value={session}
          onChange={(e) => setSession(e.target.value)}
          placeholder="session id"
          className="border border-gray-300 rounded px-3 py-2 text-sm w-48"
        />
        <button onClick={handleFetch} disabled={loading} className="px-4 py-2 rounded bg-indigo-600 text-white disabled:opacity-60">
          View report
        </button>
      </div>
      <div className="bg-white border border-gray-200 rounded p-4 min-h-[300px]">
        {loading ? <div className="text-gray-500 italic">Loading…</div> : (
          <div className="text-sm text-gray-700 whitespace-pre-wrap break-words">{content || "No report content."}</div>
        )}
      </div>
    </div>
  );
}
