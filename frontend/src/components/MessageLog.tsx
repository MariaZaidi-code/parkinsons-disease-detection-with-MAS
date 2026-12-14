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
  if (typeof text === "string" && text.trim()) return toPlainWords(text);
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
      className={`px-2 py-0.5 rounded-full text-xs border transition ${
        filter === k
          ? "bg-cyan-500/20 border-cyan-400/60 text-cyan-200"
          : "border-slate-700 text-slate-400 hover:text-slate-200 hover:border-slate-600"
      }`}
    >
      {agentName(k)}
    </button>
  );

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-2 mb-2 flex-wrap">
        <span className="text-xs font-semibold text-slate-400 uppercase">Team activity</span>
        <div className="flex gap-1 overflow-x-auto">{["all", "data", "ml", "diagnosis", "critic", "reporter", "ui"].map(chip)}</div>
        <input
          value={typeFilter}
          onChange={(e) => setTypeFilter(e.target.value)}
          placeholder="Filter by words…"
          className="text-xs border border-slate-700 rounded px-2 py-1 ml-2 w-32 bg-slate-950 text-slate-200 placeholder:text-slate-600 outline-none focus:border-cyan-400/50"
        />
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto space-y-1.5 pr-1">
        {filtered.length === 0 ? (
          <div className="text-slate-500 p-2 leading-relaxed text-xs">
            Nothing yet. Run a case — the team activity will appear here as
            each agent hands work to the next.
          </div>
        ) : (
          filtered.slice().reverse().map((m) => (
            <div
              key={m.id}
              className="p-2.5 rounded-lg bg-[#0E1422] border border-slate-800"
            >
              <div className="flex justify-between text-[11px] mb-0.5 gap-2">
                <span
                  className={`font-semibold ${
                    m.sender === "data"
                      ? "text-cyan-300"
                      : m.sender === "ml"
                        ? "text-pink-300"
                        : m.sender === "ui"
                          ? "text-amber-300"
                          : "text-slate-200"
                  }`}
                >
                  {agentName(m.sender)}
                </span>
                <span className="text-slate-500">to {agentName(m.receiver)}</span>
              </div>
              <div className="text-slate-300 text-xs leading-snug">{plainSummary(m)}</div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
