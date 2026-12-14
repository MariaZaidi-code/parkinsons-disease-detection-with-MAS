import { useMemo, useState } from "react";
import { type MessageItem } from "../types";
import { toPlainWords } from "../plain";

type MessageLogProps = { messages: MessageItem[] };

const AGENT_NAMES: Record<string, string> = {
  all: "Everyone",
  data: "Data Agent",
  ml: "Model Agent",
  diagnosis: "Diagnosis Agent",
  critic: "Checker",
  reporter: "Reporter",
  ui: "You",
};

function agentName(id: string): string {
  return AGENT_NAMES[id] ?? id.replace(/_/g, " ");
}

/** One plain sentence describing a message — payloads are never dumped raw. */
function plainSummary(m: MessageItem): string {
  const p: any = m.payload;
  const text =
    (p && typeof p === "object" &&
      (p.summary || p.message || p.detail || p.text || p.note)) ||
    null;
  if (typeof text === "string" && text.trim()) {
    if (/\(event\)\s*$/.test(text) || /\bto all\b/.test(text))
      return "Sent a message to the whole team.";
    const plain = toPlainWords(text);
    return plain.charAt(0).toUpperCase() + plain.slice(1);
  }
  const type = m.type.toLowerCase();
  if (type.includes("observation") || type.includes("observe"))
    return "Shared the case observations with the team.";
  if (type.includes("stop")) return "Asked everyone to stop.";
  if (type.includes("broadcast")) return "Sent a message to the whole team.";
  if (type.includes("result") || type.includes("response") || type.includes("done"))
    return "Sent back a result.";
  if (type.includes("request") || type.includes("task"))
    return "Asked for a step to be done.";
  return "Sent a message to the team.";
}

export default function MessageLog({ messages }: MessageLogProps) {
  const [filter, setFilter] = useState<"all" | "data" | "ml" | "diagnosis" | "critic" | "reporter" | "ui">("all");
  const [typeFilter, setTypeFilter] = useState("");

  const filtered = useMemo(() => {
    return messages.filter((m) => {
      if (filter !== "all" && m.sender !== filter && m.receiver !== filter) return false;
      if (typeFilter && !m.type.toLowerCase().includes(typeFilter.toLowerCase())) return false;
      return true;
    });
  }, [messages, filter, typeFilter]);

  const chip = (k: string) => (
    <button
      key={k}
      onClick={() => setFilter(k as any)}
      className={`px-3 py-1.5 rounded-full text-xs font-medium border transition ${
        filter === k
          ? "bg-teal-700 border-teal-700 text-white"
          : "bg-white border-slate-300 text-slate-600 hover:border-slate-400"
      }`}
    >
      {agentName(k)}
    </button>
  );

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-2 mb-3 flex-wrap">
        <div className="flex gap-1.5 overflow-x-auto">{["all", "data", "ml", "diagnosis", "critic", "reporter", "ui"].map(chip)}</div>
        <input
          value={typeFilter}
          onChange={(e) => setTypeFilter(e.target.value)}
          placeholder="Filter by words…"
          className="text-xs border border-slate-300 rounded-lg px-2.5 py-1.5 ml-auto w-40 bg-white text-slate-800 placeholder:text-slate-400 outline-none focus:border-teal-600 focus:ring-1 focus:ring-teal-600"
        />
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto space-y-2 pr-1">
        {filtered.length === 0 ? (
          <div className="text-slate-500 p-4 leading-relaxed text-sm bg-slate-50 border border-dashed border-slate-200 rounded-lg">
            Nothing yet. Run a case — the team activity will appear here as
            each agent hands work to the next.
          </div>
        ) : (
          filtered.slice().reverse().map((m) => (
            <div
              key={m.id}
              className="p-3 rounded-lg bg-slate-50 border border-slate-200"
            >
              <div className="flex justify-between text-xs mb-1 gap-2">
                <span
                  className={`font-semibold ${
                    m.sender === "data"
                      ? "text-teal-700"
                      : m.sender === "ml"
                        ? "text-rose-600"
                        : m.sender === "ui"
                          ? "text-amber-700"
                          : "text-slate-700"
                  }`}
                >
                  {agentName(m.sender)}
                </span>
                <span className="text-slate-400">to {agentName(m.receiver)}</span>
              </div>
              <div className="text-slate-600 text-[13px] leading-relaxed">{plainSummary(m)}</div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
