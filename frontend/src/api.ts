import { type CaseItem, type MessageItem, type RunResult, type EvalRow, type ChartData } from "./types";

const BASE = import.meta.env.VITE_API_BASE || "";

/** Fetch with a hard timeout (ms). Rejects with a TimeoutError on expiry. */
async function fetchWithTimeout(
  input: RequestInfo | URL,
  init?: RequestInit,
  ms: number = 25000,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    const r = await fetch(input, { ...init, signal: controller.signal });
    return r;
  } finally {
    clearTimeout(timer);
  }
}

type RunBody = { case_id: string; method: string };

export async function getCases(): Promise<{ cases: CaseItem[]; count: number }> {
  const r = await fetchWithTimeout(`${BASE}/api/cases`);
  if (!r.ok) throw new Error(`cases ${r.status}`);
  return r.json();
}

export async function getMethods(): Promise<{ methods: string[] }> {
  const r = await fetchWithTimeout(`${BASE}/api/methods`);
  if (!r.ok) throw new Error(`methods ${r.status}`);
  return r.json();
}

export async function runCase(body: RunBody): Promise<any> {
  const r = await fetchWithTimeout(`${BASE}/api/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`run ${r.status}`);
  return r.json();
}

export async function stopCase(): Promise<any> {
  const r = await fetchWithTimeout(`${BASE}/api/stop`, { method: "POST" });
  if (!r.ok) throw new Error(`stop ${r.status}`);
  return r.json();
}

export async function getHealth(): Promise<any> {
  const r = await fetchWithTimeout(`${BASE}/api/health`);
  if (!r.ok) throw new Error(`health ${r.status}`);
  return r.json();
}

export async function getMemory(): Promise<any> {
  const r = await fetchWithTimeout(`${BASE}/api/memory`);
  if (!r.ok) throw new Error(`memory ${r.status}`);
  return r.json();
}

export async function getResults(): Promise<any> {
  const r = await fetchWithTimeout(`${BASE}/api/results`);
  if (!r.ok) throw new Error(`results ${r.status}`);
  return r.json();
}

export async function getReport(sessionId: string): Promise<any> {
  const r = await fetchWithTimeout(`${BASE}/api/report/${sessionId}`);
  if (!r.ok) throw new Error(`report ${r.status}`);
  return r.json();
}

/** LLM provider / cooldown / cache / last-fallback status (GET /api/llm/status). */
export async function getLLMStatus(probe: number = 0): Promise<any> {
  const r = await fetchWithTimeout(`${BASE}/api/llm/status?probe=${probe}`);
  if (!r.ok) throw new Error(`llm/status ${r.status}`);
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
 * Error classification for the run call so the UI can show friendly messages.
 */
export class RunError extends Error {
  kind: "service_busy" | "unreachable" | "unknown";
  constructor(kind: RunError["kind"], message: string) {
    super(message);
    this.kind = kind;
    this.name = "RunError";
  }
}

/**
 * Runs one real case through the backend detection pipeline
 * (POST /api/run) and maps the DiagnosisResult onto the workbench UI.
 * `caseId` selects the case to diagnose; when omitted the first available
 * case is used. Throws RunError on failure so the UI can show a friendly
 * message; returns null only when there are no cases at all.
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
        message: t.text,
      };
    });

    // Honest labeling: capture which provider/mode produced this result.
    const provider = r.provider ?? diag.provider ?? null;
    const fallback_used = r.fallback_used ?? diag.fallback_used ?? false;
    const reason = r.reason ?? diag.reason ?? null;

    // Translate technical labels into plain words.
    const labelWord = r.label === "PD" ? "Possible Parkinson's signs" : "No strong signs";
    const howSure = Math.round(r.confidence * 100);

    const md = [
      `# Voice check report — ${target.recording_id}`,
      ``,
      `We checked voice recording "${target.recording_id}" with a team of five AI helpers.`,
      ``,
      `## Result`,
      ``,
      `- **What we found:** ${labelWord}`,
      `- **How sure we are:** ${howSure}%`,
      ``,
      `## What the AI team did`,
      ``,
      `- The Listener read the voice recording.`,
      `- The Pattern Finder compared it with examples the system learned from.`,
      `- The Decision Maker combined everything into one answer.`,
      `- The Checker double-checked the answer before it was shared.`,
      `- The Writer put this report together in plain words.`,
      ``,
      `> Research prototype for decision support. Not a medical device.`,
    ].join("\n");

    return {
      metrics: {
        patientId: target.subject_id || target.case_id,
        riskProbability: pd ? r.confidence * 100 : (1 - r.confidence) * 100,
        riskLabel: labelWord,
        riskSubtext: pd
          ? `We found possible Parkinson's signs with ${howSure}% confidence.`
          : `We did not find strong Parkinson's signs (about ${100 - howSure}% confident the voice sounds healthy).`,
        cited,
        provider,
        fallback_used,
        reason,
      },
      traces: feed,
      reportMarkdown: md,
      label: r.label,
      confidence: r.confidence,
      stopReason: diag.stop_reason,
      revisions: diag.revisions,
    };
  } catch (exc: any) {
    if (exc instanceof RunError) throw exc;
    const msg = String(exc?.message ?? "");
    // HTTP 429 / 503 from the run endpoint => AI service busy
    if (msg.includes("run 429") || msg.includes("run 503") || msg.includes("429") || msg.includes("503")) {
      throw new RunError("service_busy", "The AI service is busy right now. We switched to a backup, or please wait a minute and try again.");
    }
    // Network/DNS/timeout/abort => backend unreachable
    if (
      msg.includes("Failed to fetch") ||
      msg.includes("network") ||
      msg.includes("aborted") ||
      msg.includes("timeout") ||
      msg.includes("ECONNREFUSED")
    ) {
      throw new RunError("unreachable", "We could not reach the checking service. Please make sure the backend is running and try again.");
    }
    throw new RunError("unknown", "The check could not be completed. Please try again.");
  }
}

/** Ask a RAG-grounded question (POST /api/ask; Gemini in real mode). */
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
