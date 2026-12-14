import { type CaseItem, type MessageItem, type RunResult, type EvalRow, type ChartData } from "./types";
import { confidenceWords, humanizeFeature, toPlainWords } from "./plain";

const BASE = import.meta.env.VITE_API_BASE || "";

type RunBody = { case_id: string; method: string };

export async function getCases(): Promise<{ cases: CaseItem[]; count: number }> {
  const r = await fetch(`${BASE}/api/cases`);
  if (!r.ok) throw new Error(`cases ${r.status}`);
  return r.json();
}

export async function getMethods(): Promise<{ methods: string[] }> {
  const r = await fetch(`${BASE}/api/methods`);
  if (!r.ok) throw new Error(`methods ${r.status}`);
  return r.json();
}

export async function runCase(body: RunBody): Promise<any> {
  const r = await fetch(`${BASE}/api/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`run ${r.status}`);
  return r.json();
}

export async function stopCase(): Promise<any> {
  const r = await fetch(`${BASE}/api/stop`, { method: "POST" });
  if (!r.ok) throw new Error(`stop ${r.status}`);
  return r.json();
}

export async function getHealth(): Promise<any> {
  const r = await fetch(`${BASE}/api/health`);
  if (!r.ok) throw new Error(`health ${r.status}`);
  return r.json();
}

export async function getMemory(): Promise<any> {
  const r = await fetch(`${BASE}/api/memory`);
  if (!r.ok) throw new Error(`memory ${r.status}`);
  return r.json();
}

export async function getResults(): Promise<any> {
  const r = await fetch(`${BASE}/api/results`);
  if (!r.ok) throw new Error(`results ${r.status}`);
  return r.json();
}

export async function getReport(sessionId: string): Promise<any> {
  const r = await fetch(`${BASE}/api/report/${sessionId}`);
  if (!r.ok) throw new Error(`report ${r.status}`);
  return r.json();
}

export function connectSSE(onEvent: (ev: any) => void, onClose?: () => void) {
  const es = new EventSource(`${BASE}/api/stream`);
  es.onmessage = (e) => {
    try { onEvent(JSON.parse(e.data)); } catch { onEvent({ raw: e.data }); }
  };
  es.onerror = () => { es.close(); onClose?.(); };
  return es;
}

export { type CaseItem, type MessageItem, type RunResult, type EvalRow, type ChartData };

// ---------------------------------------------------------------- 3D workbench integration
export type SimulationRunResponse = {
  metrics: Partial<import("./types").DiagnosticMetrics>;
  traces: import("./types").TraceFeedEntry[];
  reportMarkdown: string;
  label: string;
  confidence: number;
  stopReason: string;
  revisions: number;
};

export async function getTracker(): Promise<{ items: any[] }> {
  const r = await fetch(`${BASE}/api/tracker`);
  if (!r.ok) throw new Error(`tracker ${r.status}`);
  return r.json();
}

const TRACE_AGENT: Record<string, import("./types").AgentId> = {
  data: "data",
  ml: "ml",
  critic: "critic",
  revision: "critic",
};

function traceAgentOf(kind: string): import("./types").AgentId {
  if (kind in TRACE_AGENT) return TRACE_AGENT[kind]!;
  return "diagnosis";
}

function agentLabelOf(id: import("./types").AgentId): string {
  return `${id.charAt(0).toUpperCase()}${id.slice(1)} Agent`;
}

/**
 * Runs one real case through the backend detection pipeline
 * (POST /api/run) and maps the DiagnosisResult onto the workbench UI.
 * `caseId` selects the case to diagnose; when omitted the first available
 * case is used. Returns null when the backend is unreachable so the UI
 * can fall back to its interactive demo episode.
 */
export async function triggerBackendRun(
  method: string = "tot",
  caseId?: string | null,
): Promise<SimulationRunResponse | null> {
  try {
    const cases = await getCases();
    if (!cases.cases.length) return null;
    const target =
      (caseId ? cases.cases.find((c) => c.case_id === caseId) : undefined) ??
      cases.cases.find((c) => c.subject_id) ??
      cases.cases[0];
    if (!target) return null;
    const diag = await runCase({ case_id: target.case_id, method });
    const r = diag?.result;
    if (!r || !r.label) return null;

    const pd = r.label === "PD";
    const cited = r.cited_values ?? {};

    const feed: import("./types").TraceFeedEntry[] = (r.trace ?? []).map((t: any, i: number) => {
      const agentId = traceAgentOf(t.kind);
      const secs = 2 + i * 6;
      const mm = String(Math.floor(secs / 60)).padStart(2, "0");
      const ss = String(secs % 60).padStart(2, "0");
      return {
        id: `run-${i}`,
        timestamp: `${mm}:${ss}`,
        agentId,
        agentLabel: agentLabelOf(agentId),
        message: toPlainWords(t.text),
      };
    });

    const stopPlain: Record<string, string> = {
      final_answer: "it reached a final answer",
      max_revisions: "the checker asked for changes twice, then the answer stood",
      human_stop: "it was stopped on request",
    };
    const md = [
      `# Parkinson's screening summary`,
      ``,
      `- **Case:** ${target.case_id}`,
      `- **Answer:** ${
        pd
          ? `Leans toward Parkinson's (${confidenceWords(r.confidence)})`
          : `Leans toward healthy (${confidenceWords(r.confidence)})`
      }`,
      `- **How it decided:** by weighing the voice features in the library and checking them carefully`,
      `- **Finish:** ${stopPlain[String(diag.stop_reason)] ?? "it finished"}`,
      `- **Checker:** ${diag.critic_approved ? "passed its checks" : "did not pass every check — please treat this answer with extra care"}`,
      `- **Past experience:** ${(diag.memory_used ?? []).length ? "used to inform this answer" : "not needed this time"}`,
      `- **Voice features behind the answer:** ${Object.keys(cited).map(humanizeFeature).join(", ") || "none highlighted"}`,
      ``,
      `> Written in plain words by the screening system. This is a teaching prototype, not a medical device.`,
    ].join("\n");

    return {
      metrics: {
        patientId: target.subject_id || target.case_id,
        riskProbability: pd ? r.confidence * 100 : (1 - r.confidence) * 100,
        riskLabel: pd ? "Leans toward Parkinson's" : "Leans toward healthy",
        riskSubtext: pd
          ? `The system leans toward Parkinson's and is ${confidenceWords(r.confidence)}.`
          : `The system leans toward healthy and is ${confidenceWords(r.confidence)}.`,
        cited,
      },
      traces: feed,
      reportMarkdown: md,
      label: r.label,
      confidence: r.confidence,
      stopReason: diag.stop_reason,
      revisions: diag.revisions,
    };
  } catch {
    return null;
  }
}

/** Ask a library question (POST /api/ask; Groq in real mode, library passages otherwise). */
export async function askQuestion(
  question: string,
  caseId?: string | null,
): Promise<import("./types").AskResponse> {
  const r = await fetch(`${BASE}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, case_id: caseId ?? null }),
  });
  if (!r.ok) throw new Error(`ask ${r.status}`);
  return r.json();
}

/** List replayable reflection-report sessions (GET /api/sessions). */
export async function getSessions(): Promise<{ sessions: import("./types").SessionItem[]; count: number }> {
  const r = await fetch(`${BASE}/api/sessions`);
  if (!r.ok) throw new Error(`sessions ${r.status}`);
  return r.json();
}

/** Fetch one session's reflection report (GET /api/report/{id}). */
export async function getSessionReport(sessionId: string): Promise<{ content: string }> {
  const r = await fetch(`${BASE}/api/report/${encodeURIComponent(sessionId)}`);
  if (!r.ok) throw new Error(`report ${r.status}`);
  return r.json();
}
