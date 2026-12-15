import { useMemo, useState } from "react";
import { type MessageItem } from "../types";

type MessageLogProps = { messages: MessageItem[] };

const SENDER_LABELS: Record<string, string> = {
  data: 'Listener',
  ml: 'Pattern Finder',
  diagnosis: 'Decision Maker',
  critic: 'Checker',
  reporter: 'Writer',
  ui: 'You',
};

function describePayload(payload: any): string {
  if (!payload) return "";
  if (typeof payload === "string") return payload;
  if (typeof payload === "object") {
    const parts: string[] = [];
    if (payload.detail) parts.push(String(payload.detail));
    if (payload.text) parts.push(String(payload.text));
    if (payload.agent) parts.push(`from ${payload.agent}`);
    if (payload.tag) parts.push(`step: ${payload.tag}`);
    if (parts.length > 0) return parts.join(" · ");
    return JSON.stringify(payload).slice(0, 160);
  }
  return String(payload).slice(0, 160);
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
      className={`px-2 py-0.5 rounded text-xs border transition ${
        filter === k
          ? "bg-cyan-500/20 border-cyan-400/60 text-cyan-200"
          : "border-slate-700 text-slate-400 hover:text-slate-200 hover:border-slate-600"
      }`}
    >
      {SENDER_LABELS[k] ?? k}
    </button>
  );

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-2 mb-2 flex-wrap">
        <span className="text-xs font-semibold text-slate-400 uppercase">Team messages</span>
        <div className="flex gap-1 overflow-x-auto">{["all", "data", "ml", "diagnosis", "critic", "reporter", "ui"].map(chip)}</div>
        <input
          placeholder="search messages…"
          value={typeFilter}
          onChange={(e) => setTypeFilter(e.target.value)}
          className="text-xs border border-slate-700 rounded px-2 py-1 ml-2 w-32 bg-slate-950 text-slate-200 placeholder:text-slate-600 outline-none focus:border-cyan-400/50"
        />
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto border border-slate-800 rounded-lg bg-slate-950/60 p-2 text-xs text-slate-300">
        {filtered.length === 0 ? (
          <div className="italic text-slate-600 p-2 leading-relaxed">
            No messages yet. Run a check — the helper team exchanges notes here live.
          </div>
        ) : (
          filtered.slice().reverse().map((m) => (
            <div
              key={m.id}
              id={`msg-${m.id}`}
              className="mb-1.5 p-1.5 rounded bg-[#0E1422] border border-slate-800"
            >
              <div className="flex justify-between text-[10px] mb-0.5 gap-2">
                <span
                  className={`font-bold ${
                    m.sender === "data"
                      ? "text-cyan-300"
                      : m.sender === "ml"
                        ? "text-pink-300"
                        : m.sender === "ui"
                          ? "text-amber-300"
                          : "text-slate-300"
                  }`}
                >
                  {SENDER_LABELS[m.sender] ?? m.sender}
                </span>
                <span className="text-slate-500">{m.type}</span>
                <span className="text-slate-500">→ {SENDER_LABELS[m.receiver] ?? m.receiver}</span>
              </div>
              <div className="text-slate-300 break-all leading-relaxed">{describePayload(m.payload)}</div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
