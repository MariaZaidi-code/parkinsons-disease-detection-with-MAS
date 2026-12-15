export type Label = "PD" | "HEALTHY";

export type TraceEntry = {
  kind: string;
  text: string;
  data?: any;
};

export type RunResult = {
  label: Label;
  confidence: number;
  steps: number;
  calls: number;
  tokens: number;
  cited_values: Record<string, number>;
  trace: TraceEntry[];
};

export type DiagnosisResult = {
  result: RunResult;
  revisions: number;
  stop_reason: string;
  memory_used: string[];
};

export type CaseItem = {
  case_id: string;
  subject_id: string;
  recording_id: string;
  /** Gold label — only present when the API was called with ?reveal=1. */
  label?: Label;
};

export type MessageItem = {
  id: string;
  sender: string;
  receiver: string;
  type: string;
  payload: any;
  timestamp: number;
};

export type EvalRow = {
  method: string;
  implementation: string;
  accuracy: number;
  balanced_accuracy: number;
  pd_recall: number;
  f1: number;
  consistency: number;
  execution_time_s: number;
  reasoning_steps: number;
  llm_calls: number;
  tokens: number;
  hallucination_rate: string;
  fallback_rate: number;
};

export type ChartData = {
  methods: string[];
  accuracy: number[];
  f1: number[];
  time_s: number[];
};

// ---------------------------------------------------------------- 3D clinical workbench UI types
export type AgentId = "data" | "ml" | "diagnosis" | "critic" | "reporter";

export type AgentStatus = "IDLE" | "ACTIVE" | "PROCESSING" | "REASONING" | "AUDITING" | "READY";

export type CameraPreset = "isometric" | "topdown" | "focus" | "trace";

export type AgentInfo = {
  id: AgentId;
  botName: string;
  title: string;
  roleSubtitle: string;
  status: AgentStatus;
  progress: number;
  colorHex: string;
  accentClass: string;
  metricSummary: string;
};

// One entry in the right-sidebar live trace feed (distinct from RunResult.trace).
export type TraceFeedEntry = {
  id: string;
  timestamp: string;
  agentId: AgentId;
  agentLabel: string;
  message: string;
};

export type DiagnosticMetrics = {
  /** Case/subject id of the last run, or '—' before any run. */
  patientId: string;
  /** PD probability of the last run; null until a run completes. */
  riskProbability: number | null;
  riskLabel: string;
  riskSubtext: string;
  /** Real biomarker values cited by the last run (empty before a run). */
  cited: Record<string, number>;
  busMessages: number;
  accuracyPct: number | null;
  /** Honest labeling: which provider produced the result. */
  provider: string | null;
  /** True when a fallback/mock produced this instead of a live provider. */
  fallback_used: boolean;
  /** Human-readable reason (e.g. "gemini 429"). */
  reason: string | null;
};

export type AskResponse = {
  question: string;
  answer: string;
  sources: string[];
  mode: string;
  fallback_used: boolean;
};

export type SessionItem = {
  session_id: string;
  path: string;
  mtime: number;
};

export type RequirementItem = {
  id: string;
  label: string;
  passed: boolean;
};
