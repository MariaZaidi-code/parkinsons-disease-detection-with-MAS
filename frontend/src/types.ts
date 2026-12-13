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
  label: Label;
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
  stub: string;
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
  patientId: string;
  riskProbability: number;
  riskLabel: string;
  riskSubtext: string;
  tremorHz: number;
  pitchVarianceHz: number;
  snrDb: number;
  jitterPct: number;
  shimmerPct: number;
  busMessages: number;
  accuracyPct: number | null;
};

export type RequirementItem = {
  id: string;
  label: string;
  passed: boolean;
};
