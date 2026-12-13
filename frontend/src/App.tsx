import { useState, useEffect, useRef, lazy, Suspense } from 'react';
import {
  Activity,
  Cpu,
  GitBranch,
  ShieldCheck,
  FileText,
  CheckCircle2,
  Download,
  Sparkles,
  X,
} from 'lucide-react';
import {
  AgentId,
  AgentInfo,
  CameraPreset,
  CaseItem,
  DiagnosticMetrics,
  MessageItem,
  RequirementItem,
  TraceFeedEntry,
} from './types';
import { AgentSimulation3D } from './components/AgentSimulation3D';
import {
  triggerBackendRun,
  getCases,
  getHealth,
  getTracker,
  getResults,
  connectSSE,
} from './api';
import MessageLog from './components/MessageLog';
import RequirementTracker from './components/RequirementTracker';

const PageEvaluation = lazy(() => import('./pages/Evaluation'));

const TABS = [
  'Simulation Map',
  'Multi-Agent Bus',
  'Telemetry',
  'Reasoning Logs',
  'Evaluation Reports',
] as const;
type Tab = (typeof TABS)[number];

const INITIAL_AGENTS: AgentInfo[] = [
  {
    id: 'data',
    botName: 'DATA_BOT',
    title: 'DATA AGENT',
    roleSubtitle: 'Audio Ingestion • Jitter 1.84% • Shimmer 4.12%',
    status: 'ACTIVE',
    progress: 100,
    colorHex: '#00E5FF',
    accentClass: 'border-cyan-500/50 shadow-cyan-500/10',
    metricSummary: '24kHz UCI Acoustic Stream',
  },
  {
    id: 'ml',
    botName: 'ML_BOT',
    title: 'ML AGENT',
    roleSubtitle: 'Ensemble RF • Feature Vector Extract • 42 Biomarkers',
    status: 'PROCESSING',
    progress: 88,
    colorHex: '#FF2A85',
    accentClass: 'border-pink-500/50 shadow-pink-500/10',
    metricSummary: 'RF + Ensemble Prob: 0.78',
  },
  {
    id: 'diagnosis',
    botName: 'DIAGNOSIS AGENT',
    title: 'DIAGNOSIS AGENT',
    roleSubtitle: 'Reasoning Mode: Tree-of-Thought (ToT) • Cons. 94.8%',
    status: 'REASONING',
    progress: 92,
    colorHex: '#8B5CF6',
    accentClass: 'border-violet-500/50 shadow-violet-500/10',
    metricSummary: 'ToT Multi-Branch Synthesis',
  },
  {
    id: 'critic',
    botName: 'CRITIC AGENT',
    title: 'CRITIC AGENT',
    roleSubtitle: 'Policy Audit • Cross-Agent Verification • Passed',
    status: 'AUDITING',
    progress: 96,
    colorHex: '#F59E0B',
    accentClass: 'border-amber-500/50 shadow-amber-500/10',
    metricSummary: 'Clinical Guardrails Verified',
  },
  {
    id: 'reporter',
    botName: 'REPORTER AGENT',
    title: 'REPORTER AGENT',
    roleSubtitle: 'EHR Report Compilation • Markdown Ready',
    status: 'READY',
    progress: 100,
    colorHex: '#10B981',
    accentClass: 'border-emerald-500/50 shadow-emerald-500/10',
    metricSummary: 'Structured Summary Sealed',
  },
];

const AGENT_LABELS: Record<AgentId, string> = {
  data: 'Data Agent',
  ml: 'ML Agent',
  diagnosis: 'Diagnosis Agent',
  critic: 'Critic Agent',
  reporter: 'Reporter Agent',
};

const TRACKER_LABELS: Record<string, string> = {
  'Communication (3 mechanisms)': 'Multi-Agent Bus Connected',
  Coordination: 'Multi-Agent Consensus Achieved',
  Observation: 'Audio Baseline Ingestion Passed',
  Reasoning: 'Reasoning Methods Executed',
  Loops: 'Bounded Loops With Stop Reasons',
  Adaptation: 'Policy Adaptation Active',
  Memory: 'Memory Layers Wired',
  Reflection: 'Reflection Events Logged',
  'Hallucination guard': 'Critic Hallucination Guard',
  RAG: 'RAG Biomarker Sync Complete',
};

const INITIAL_FEED: TraceFeedEntry[] = [
  {
    id: 't1',
    timestamp: '00:02',
    agentId: 'data',
    agentLabel: 'Data Agent',
    message: 'Voice audio sample ingested successfully (Jitter: 1.84%, Shimmer: 4.12%)',
  },
  {
    id: 't2',
    timestamp: '00:08',
    agentId: 'ml',
    agentLabel: 'ML Agent',
    message: 'Extracted 42 acoustic markers; RF Ensemble prediction = 0.78',
  },
  {
    id: 't3',
    timestamp: '00:15',
    agentId: 'diagnosis',
    agentLabel: 'Diagnosis Agent',
    message: 'Initiated Tree-of-Thought (ToT); evaluated vocal tremor vs fatigue',
  },
  {
    id: 't4',
    timestamp: '00:22',
    agentId: 'critic',
    agentLabel: 'Critic Agent',
    message: 'Validated clinical guidelines & policy guardrails; bias check passed',
  },
  {
    id: 't5',
    timestamp: '00:30',
    agentId: 'reporter',
    agentLabel: 'Reporter Agent',
    message: 'Generated clinical summary report ready for physician review',
  },
];

const DEFAULT_REPORT = `# PARKINSON'S MAS // CLINICAL DIAGNOSTIC SUMMARY

- **Patient ID:** PX-8842-A
- **Status:** Awaiting first simulation run — click the center stage to run the multi-agent pipeline.
- **Pipeline:** data → ml → diagnosis (ToT) → critic → reporter
- **Guardrails:** Critic policy audit + grounded citations

> Decision-support prototype, NOT a medical device.`;

function isAgentId(v: unknown): v is AgentId {
  return v === 'data' || v === 'ml' || v === 'diagnosis' || v === 'critic' || v === 'reporter';
}

function clockNow(): string {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:${String(
    d.getSeconds(),
  ).padStart(2, '0')}`;
}

export function App() {
  const [activeTab, setActiveTab] = useState<Tab>('Simulation Map');
  const [agents, setAgents] = useState<AgentInfo[]>(INITIAL_AGENTS);
  const [feed, setFeed] = useState<TraceFeedEntry[]>(INITIAL_FEED);
  const [messages, setMessages] = useState<MessageItem[]>([]);
  const [requirements, setRequirements] = useState<RequirementItem[]>([]);
  const [eventTick, setEventTick] = useState(0);
  const [mock, setMock] = useState(false);
  const [fps, setFps] = useState(60);
  const [metrics, setMetrics] = useState<DiagnosticMetrics>({
    patientId: 'PX-8842-A',
    riskProbability: 74.8,
    riskLabel: 'POSITIVE BIOMARKER INDEX',
    riskSubtext: 'Moderate-High Acoustic Neuro-Marker Signature',
    tremorHz: 3.2,
    pitchVarianceHz: 14.8,
    snrDb: 28.4,
    jitterPct: 1.84,
    shimmerPct: 4.12,
    busMessages: 0,
    accuracyPct: null,
  });

  const [selectedAgentId, setSelectedAgentId] = useState<AgentId | null>(null);
  const [activeAgentId, setActiveAgentId] = useState<AgentId | null>('diagnosis');
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [hasStarted, setHasStarted] = useState<boolean>(false);
  const [speed, setSpeed] = useState<number>(1);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('isometric');
  const [isMuted, setIsMuted] = useState<boolean>(false);
  const [reportModalOpen, setReportModalOpen] = useState<boolean>(false);
  const [reportText, setReportText] = useState<string>(DEFAULT_REPORT);
  const [running, setRunning] = useState(false);
  const [caseOptions, setCaseOptions] = useState<CaseItem[]>([]);
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);
  const feedRef = useRef<TraceFeedEntry[]>(feed);
  feedRef.current = feed;

  // Case list for the header selector (GET /api/cases)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const c = await getCases();
        if (cancelled) return;
        const list = c.cases ?? [];
        setCaseOptions(list);
        if (list.length > 0 && !selectedCaseId) {
          setSelectedCaseId(list[0]?.case_id ?? null);
        }
      } catch {
        /* backend offline — selector stays empty, demo run still works */
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Backend health + real evaluation accuracy for the header pill
  useEffect(() => {
    (async () => {
      try {
        const h = await getHealth();
        setMock(String(h.llm_mode).toLowerCase() === 'mock');
      } catch {
        setMock(true);
      }
      try {
        const res = await getResults();
        const rows: any[] = Array.isArray(res?.csv) ? res.csv : [];
        const ml = rows.find((r) => r.method === 'ml_only');
        if (ml && typeof ml.accuracy === 'number') {
          setMetrics((m) => ({ ...m, accuracyPct: Math.round(ml.accuracy * 1000) / 10 }));
        }
      } catch {
        /* backend offline — pill stays "—" */
      }
    })();
  }, []);

  // Requirement strip from the real /api/tracker (driven by logs/events.jsonl)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const t = await getTracker();
        if (cancelled) return;
        const items: RequirementItem[] = (t.items ?? []).map((it: any, i: number) => ({
          id: `req-${i}`,
          label: TRACKER_LABELS[it.item] ?? it.item,
          passed: it.status === 'done',
        }));
        setRequirements(items.slice(0, 5));
      } catch {
        /* offline — strip stays empty */
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [eventTick]);

  // SSE: bus messages + live reasoning feed + agent activity
  useEffect(() => {
    const es = connectSSE(
      (ev) => {
        if (!ev) return;
        if (ev.type === 'stop.requested') {
          setMessages((prev) => [
            ...prev,
            {
              id: 'stop',
              sender: 'system',
              receiver: 'all',
              type: 'stop',
              payload: ev.payload,
              timestamp: Date.now() / 1000,
            },
          ]);
          return;
        }
        if (ev.sender || ev.type) {
          setMessages((prev) => [...prev, ev as MessageItem]);
          setMetrics((m) => ({ ...m, busMessages: m.busMessages + 1 }));
        }
        if (ev.type === 'event' && ev.payload) {
          setEventTick((t) => t + 1);
          const p = ev.payload;
          const agentId: AgentId = isAgentId(p.agent) ? p.agent : 'diagnosis';
          const entry: TraceFeedEntry = {
            id: String(p.id ?? `ev-${Date.now()}-${Math.random()}`),
            timestamp: clockNow(),
            agentId,
            agentLabel: AGENT_LABELS[agentId],
            message: `[${p.tag}] ${p.detail}`,
          };
          setFeed((prev) => [entry, ...prev].slice(0, 60));
          setAgents((prev) =>
            prev.map((a) =>
              a.id === agentId
                ? {
                    ...a,
                    status: (p.tag ?? '').startsWith('STOP') ? 'READY' : 'ACTIVE',
                    progress: Math.min(100, a.progress + 6),
                  }
                : a,
            ),
          );
          setActiveAgentId(agentId);
        }
      },
      () => {},
    );
    return () => es.close();
  }, []);

  // Cycle active agent highlight while the diorama is playing
  useEffect(() => {
    if (!isPlaying) return;
    const order: AgentId[] = ['data', 'ml', 'diagnosis', 'critic', 'reporter'];
    let idx = 0;
    const interval = setInterval(() => {
      idx = (idx + 1) % order.length;
      setActiveAgentId(order[idx] ?? 'diagnosis');
    }, Math.max(900, 2600 / speed));
    return () => clearInterval(interval);
  }, [isPlaying, speed]);

  const handleStartSimulation = async () => {
    setHasStarted(true);
    setIsPlaying(true);
    setRunning(true);
    try {
      const live = await triggerBackendRun('tot', selectedCaseId);
      if (live) {
        setMetrics((m) => ({ ...m, ...live.metrics }));
        if (live.traces.length > 0) setFeed(live.traces);
        setReportText(live.reportMarkdown);
        setAgents((prev) => prev.map((a) => ({ ...a, progress: 100, status: 'READY' as const })));
      } else {
        setFeed((prev) => [
          {
            id: `run-${Date.now()}`,
            timestamp: clockNow(),
            agentId: 'diagnosis' as const,
            agentLabel: 'Multi-Agent Swarm',
            message:
              'Backend unreachable — interactive demo episode (start the API on :8000 for live runs)',
          },
          ...prev,
        ].slice(0, 60));
      }
    } finally {
      setRunning(false);
    }
  };

  const handleExportEhr = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      metrics,
      agents,
      traces: feed,
      requirements,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${metrics.patientId}_mas_ehr_export.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const renderAgentIcon = (id: AgentId, color: string) => {
    const props = { className: 'w-4 h-4', style: { color } };
    switch (id) {
      case 'data':
        return <Activity {...props} />;
      case 'ml':
        return <Cpu {...props} />;
      case 'diagnosis':
        return <GitBranch {...props} />;
      case 'critic':
        return <ShieldCheck {...props} />;
      case 'reporter':
        return <FileText {...props} />;
    }
  };

  const traceBorderColor: Record<AgentId, string> = {
    data: 'border-l-cyan-400',
    ml: 'border-l-pink-500',
    diagnosis: 'border-l-violet-500',
    critic: 'border-l-amber-400',
    reporter: 'border-l-emerald-400',
  };

  // Circular Gauge SVG Math
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const arcFraction = 0.75; // 270 degree gauge
  const strokeDasharray = `${circumference * arcFraction} ${circumference}`;
  const filledLength = circumference * arcFraction * (metrics.riskProbability / 100);

  const visibleFeed = selectedAgentId
    ? feed.filter((f) => f.agentId === selectedAgentId)
    : feed;

  return (
    <div className="min-h-screen h-screen flex flex-col bg-[#080C14] text-slate-100 font-sans overflow-hidden select-none">
      {/* TOP HEADER BAR */}
      <header className="h-14 px-4 border-b border-slate-800/90 bg-[#0B101B] flex items-center justify-between gap-4 shrink-0">
        {/* Brand Title */}
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500/20 to-violet-600/30 border border-cyan-400/40 flex items-center justify-center shadow-[0_0_15px_rgba(0,229,255,0.2)]">
            <Activity className="w-4 h-4 text-cyan-300" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-wide text-white flex items-center gap-2">
              PARKINSON&apos;S MAS <span className="text-cyan-400">//</span>
              <span className="text-slate-300 font-normal text-xs hidden sm:inline">
                Multi-Agent Voice Biomarker Simulation
              </span>
            </div>
          </div>

          <div className="hidden lg:flex items-center gap-2 ml-3 px-2.5 py-1 rounded-full bg-emerald-950/60 border border-emerald-500/40 text-[10px] font-mono text-emerald-300">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            SIMULATION LIVE // {agents.filter((a) => a.status !== 'IDLE').length} ACTIVE AGENTS
          </div>
          {mock && (
            <div className="hidden md:flex items-center px-2 py-1 rounded-full bg-amber-950/60 border border-amber-500/40 text-[10px] font-mono text-amber-300">
              MOCK LLM
            </div>
          )}
        </div>

        {/* Center Navigation Tabs */}
        <nav className="hidden xl:flex items-center gap-5 h-full">
          {TABS.map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`h-full flex items-center text-xs font-medium border-b-2 transition ${
                activeTab === tab
                  ? 'border-cyan-400 text-cyan-300'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              {tab}
            </button>
          ))}
        </nav>

        {/* Right Telemetry Status Pills */}
        <div className="flex items-center gap-2 text-[11px] font-mono">
          <span className="hidden md:inline-block px-2 py-1 rounded bg-slate-900 border border-slate-800 text-cyan-300">
            WebGL: {fps} FPS
          </span>
          <span className="hidden lg:inline-block px-2 py-1 rounded bg-slate-900 border border-slate-800 text-slate-300">
            Bus: {metrics.busMessages} msgs
          </span>
          <span className="px-2 py-1 rounded bg-slate-900 border border-slate-800 text-emerald-300">
            Acc: {metrics.accuracyPct != null ? `${metrics.accuracyPct}%` : '—'}
          </span>
          {caseOptions.length > 0 ? (
            <label className="flex items-center gap-1.5 px-2 py-1 rounded bg-violet-950/60 border border-violet-500/40 text-[11px] font-mono text-violet-300">
              <span className="text-violet-400/80">CASE</span>
              <select
                value={selectedCaseId ?? ''}
                onChange={(e) => setSelectedCaseId(e.target.value || null)}
                className="bg-transparent text-violet-200 outline-none cursor-pointer max-w-[9rem] truncate"
                title="Select the case the pipeline will diagnose"
              >
                {caseOptions.map((c) => (
                  <option key={c.case_id} value={c.case_id} className="bg-slate-900 text-slate-200">
                    {c.case_id} · {c.label}
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <span className="px-2 py-1 rounded bg-violet-950/60 border border-violet-500/30 text-[11px] font-mono text-violet-300">
              {metrics.patientId}
            </span>
          )}
        </div>
      </header>

      {/* Mobile tab strip */}
      <div className="xl:hidden flex items-center gap-1 px-2 py-1.5 border-b border-slate-800 bg-[#0B101B] overflow-x-auto shrink-0">
        {TABS.map((tab) => (
          <button
            key={tab}
            onClick={() => setActiveTab(tab)}
            className={`px-2.5 py-1 rounded text-[11px] whitespace-nowrap transition ${
              activeTab === tab
                ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-400/40'
                : 'text-slate-400 border border-transparent hover:text-slate-200'
            }`}
          >
            {tab}
          </button>
        ))}
      </div>

      {activeTab === 'Simulation Map' && (
        <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-3 p-3 overflow-hidden">
          {/* LEFT SIDEBAR: AGENT SWARM STATUS & ACTIVITY */}
          <section className="lg:col-span-3 flex flex-col gap-2.5 overflow-y-auto pr-0.5">
            <div className="text-[11px] font-bold tracking-wider text-slate-400 uppercase px-1 flex items-center justify-between">
              <span>Agent Swarm Status &amp; Activity</span>
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
            </div>

            {agents.map((agent) => {
              const isSelected = selectedAgentId === agent.id;
              const isCurrent = activeAgentId === agent.id;
              return (
                <div
                  key={agent.id}
                  onClick={() => {
                    setSelectedAgentId(agent.id);
                    setCameraPreset('focus');
                  }}
                  className={`p-3 rounded-xl bg-[#0E1422]/90 border transition-all cursor-pointer ${
                    isSelected
                      ? 'border-cyan-400 ring-1 ring-cyan-400/40 bg-slate-900'
                      : isCurrent
                        ? `${agent.accentClass} shadow-lg`
                        : 'border-slate-800/90 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between mb-1.5">
                    <div className="flex items-center gap-2">
                      <div
                        className="w-7 h-7 rounded-lg flex items-center justify-center bg-slate-950 border"
                        style={{ borderColor: `${agent.colorHex}55` }}
                      >
                        {renderAgentIcon(agent.id, agent.colorHex)}
                      </div>
                      <div>
                        <div className="text-xs font-bold tracking-wide text-white">
                          {agent.title}
                        </div>
                        <div className="text-[10px] font-mono text-slate-400">
                          {agent.metricSummary}
                        </div>
                      </div>
                    </div>
                    <span
                      className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-slate-950 border"
                      style={{ color: agent.colorHex, borderColor: `${agent.colorHex}44` }}
                    >
                      {agent.status}
                    </span>
                  </div>

                  <p className="text-[11px] text-slate-300 leading-snug mb-2">
                    {agent.roleSubtitle}
                  </p>

                  {/* Glowing Progress Bar */}
                  <div className="w-full h-1.5 rounded-full bg-slate-950 overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${agent.progress}%`,
                        backgroundColor: agent.colorHex,
                        boxShadow: `0 0 10px ${agent.colorHex}`,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </section>

          {/* CENTER VIEWPORT: 3D / 2.5D AGENT SIMULATION WORKSPACE */}
          <section className="lg:col-span-6 flex flex-col gap-2.5 overflow-hidden">
            <div className="flex items-center justify-between px-1">
              <span className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
                3D / 2.5D Agent Simulation Workspace — Active Episode
              </span>
              <span className="text-[10px] font-mono text-cyan-400">
                {selectedAgentId
                  ? `FOCUS: ${selectedAgentId.toUpperCase()}_BOT`
                  : 'ORBIT: FREE'}
              </span>
            </div>

            <AgentSimulation3D
              agents={agents}
              activeAgentId={activeAgentId}
              selectedAgentId={selectedAgentId}
              isPlaying={isPlaying}
              speed={speed}
              cameraPreset={cameraPreset}
              hasStarted={hasStarted}
              isMuted={isMuted}
              onSelectAgent={(id) => {
                setSelectedAgentId(id);
                if (id) setCameraPreset('focus');
              }}
              onTogglePlay={() => setIsPlaying((p) => !p)}
              onStartSimulation={handleStartSimulation}
              onChangeSpeed={setSpeed}
              onChangePreset={setCameraPreset}
              onToggleMute={() => setIsMuted((m) => !m)}
              onFps={setFps}
            />

            {/* Bottom Requirement & Guardrail Checklist Strip */}
            <div className="px-3 py-2 rounded-xl bg-[#0E1422] border border-slate-800/90 flex flex-wrap items-center justify-between gap-2 min-h-[38px]">
              {requirements.length === 0 ? (
                <span className="text-[11px] text-slate-500 font-mono">
                  {running
                    ? 'PIPELINE RUNNING — waiting for agent events…'
                    : 'Requirement gate — start the backend (uvicorn) to load live status'}
                </span>
              ) : (
                requirements.map((req) => (
                  <div key={req.id} className="flex items-center gap-1.5 text-[11px] text-slate-300">
                    {req.passed ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    ) : (
                      <span className="w-3.5 h-3.5 rounded-full border border-amber-400/70 shrink-0 inline-block" />
                    )}
                    <span className={req.passed ? '' : 'text-amber-200/90'}>{req.label}</span>
                  </div>
                ))
              )}
            </div>
          </section>

          {/* RIGHT SIDEBAR: DIAGNOSTIC METRICS & REAL-TIME TRACE */}
          <section className="lg:col-span-3 flex flex-col gap-2.5 overflow-y-auto pl-0.5">
            <div className="text-[11px] font-bold tracking-wider text-slate-400 uppercase px-1">
              Diagnostic Metrics &amp; Real-Time Trace
            </div>

            {/* Risk Gauge & Acoustic Telemetry Card */}
            <div className="p-3.5 rounded-xl bg-[#0E1422] border border-slate-800/90">
              <div className="flex items-center gap-4">
                {/* SVG Gradient Arc Gauge */}
                <div className="relative w-28 h-28 shrink-0 flex items-center justify-center">
                  <svg className="w-full h-full -rotate-[225deg]" viewBox="0 0 128 128">
                    <defs>
                      <linearGradient id="riskGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" stopColor="#00E5FF" />
                        <stop offset="55%" stopColor="#F59E0B" />
                        <stop offset="100%" stopColor="#F43F5E" />
                      </linearGradient>
                    </defs>
                    <circle
                      cx="64"
                      cy="64"
                      r={radius}
                      fill="none"
                      stroke="#1E293B"
                      strokeWidth="10"
                      strokeDasharray={strokeDasharray}
                      strokeLinecap="round"
                    />
                    <circle
                      cx="64"
                      cy="64"
                      r={radius}
                      fill="none"
                      stroke="url(#riskGrad)"
                      strokeWidth="10"
                      strokeDasharray={`${filledLength} ${circumference}`}
                      strokeLinecap="round"
                    />
                  </svg>
                  <div className="absolute inset-0 flex flex-col items-center justify-center">
                    <span className="text-xl font-extrabold text-white">
                      {metrics.riskProbability.toFixed(1)}%
                    </span>
                  </div>
                </div>

                <div>
                  <div className="text-xs font-bold tracking-wide text-white">
                    {metrics.riskLabel}
                  </div>
                  <div className="text-[11px] text-slate-400 mt-1 leading-snug">
                    {metrics.riskSubtext}
                  </div>
                </div>
              </div>

              {/* 3 Acoustic Sub-Metrics */}
              <div className="grid grid-cols-3 gap-2 mt-3">
                <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[9px] text-slate-400 uppercase">Tremor Freq</div>
                  <div className="text-xs font-bold font-mono text-cyan-300 mt-0.5">
                    {metrics.tremorHz} Hz
                  </div>
                </div>
                <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[9px] text-slate-400 uppercase">Pitch Var</div>
                  <div className="text-xs font-bold font-mono text-pink-400 mt-0.5">
                    {metrics.pitchVarianceHz} Hz
                  </div>
                </div>
                <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[9px] text-slate-400 uppercase">Signal SNR</div>
                  <div className="text-xs font-bold font-mono text-emerald-400 mt-0.5">
                    {metrics.snrDb} dB
                  </div>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2 mt-2">
                <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[9px] text-slate-400 uppercase">Jitter</div>
                  <div className="text-xs font-bold font-mono text-cyan-300 mt-0.5">
                    {metrics.jitterPct} %
                  </div>
                </div>
                <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[9px] text-slate-400 uppercase">Shimmer</div>
                  <div className="text-xs font-bold font-mono text-pink-400 mt-0.5">
                    {metrics.shimmerPct} %
                  </div>
                </div>
              </div>
            </div>

            {/* Episodic Agent Reasoning Trace */}
            <div className="flex-1 p-3 rounded-xl bg-[#0E1422] border border-slate-800/90 flex flex-col min-h-[180px] overflow-hidden">
              <div className="text-[10px] font-bold tracking-wider text-slate-400 uppercase mb-2 flex items-center justify-between">
                <span>Episodic Agent Reasoning Trace</span>
                {selectedAgentId && (
                  <button
                    onClick={() => setSelectedAgentId(null)}
                    className="text-cyan-400 hover:text-cyan-300 normal-case"
                  >
                    show all
                  </button>
                )}
              </div>
              <div className="flex-1 overflow-y-auto space-y-2 pr-1">
                {visibleFeed.map((item) => (
                  <div
                    key={item.id}
                    onClick={() => {
                      setSelectedAgentId(item.agentId);
                      setCameraPreset('focus');
                    }}
                    className={`p-2 rounded-lg bg-slate-950/90 border border-slate-800/80 border-l-2 ${
                      traceBorderColor[item.agentId]
                    } cursor-pointer hover:bg-slate-900 transition`}
                  >
                    <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mb-0.5">
                      <span className="font-semibold text-slate-200">{item.agentLabel}</span>
                      <span>[{item.timestamp}]</span>
                    </div>
                    <p className="text-[11px] text-slate-300 leading-snug">{item.message}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Primary & Secondary Action Buttons */}
            <div className="flex flex-col gap-2">
              <button
                onClick={() => setReportModalOpen(true)}
                className="w-full py-2.5 px-4 rounded-xl font-bold text-xs tracking-wider text-white bg-gradient-to-r from-cyan-500 via-blue-600 to-violet-600 hover:brightness-110 transition shadow-[0_0_20px_rgba(56,189,248,0.25)] flex items-center justify-center gap-2"
              >
                <CheckCircle2 className="w-4 h-4" />
                GENERATE CLINICAL REPORT
              </button>
              <button
                onClick={handleExportEhr}
                className="w-full py-2 px-4 rounded-xl font-semibold text-xs tracking-wider text-slate-300 bg-slate-900 border border-slate-700 hover:border-cyan-400/50 hover:text-white transition flex items-center justify-center gap-2"
              >
                <Download className="w-3.5 h-3.5" />
                EXPORT EHR DATA
              </button>
            </div>
          </section>
        </main>
      )}

      {activeTab === 'Multi-Agent Bus' && (
        <main className="flex-1 p-3 overflow-hidden">
          <div className="h-full rounded-xl bg-[#0E1422] border border-slate-800/90 p-4 overflow-hidden flex flex-col">
            <div className="text-[11px] font-bold tracking-wider text-slate-400 uppercase mb-3 flex items-center justify-between">
              <span>Multi-Agent Message Bus — live SSE stream</span>
              <span className="text-[10px] font-mono text-cyan-400">
                {messages.length} message(s)
              </span>
            </div>
            <div className="flex-1 overflow-y-auto pr-1">
              <MessageLog messages={messages} />
            </div>
          </div>
        </main>
      )}

      {activeTab === 'Telemetry' && (
        <main className="flex-1 p-3 overflow-y-auto">
          <div className="max-w-4xl mx-auto w-full">
            <RequirementTracker refreshToken={eventTick} />
          </div>
        </main>
      )}

      {activeTab === 'Reasoning Logs' && (
        <main className="flex-1 p-3 overflow-hidden">
          <div className="h-full rounded-xl bg-[#0E1422] border border-slate-800/90 p-4 overflow-hidden flex flex-col">
            <div className="text-[11px] font-bold tracking-wider text-slate-400 uppercase mb-3 flex items-center justify-between">
              <span>Reasoning Logs — tagged events from logs/events.jsonl</span>
              <span className="text-[10px] font-mono text-cyan-400">{feed.length} entries</span>
            </div>
            <div className="flex-1 overflow-y-auto space-y-2 pr-1">
              {feed.map((item) => (
                <div
                  key={item.id}
                  className={`p-2.5 rounded-lg bg-slate-950/90 border border-slate-800/80 border-l-2 ${
                    traceBorderColor[item.agentId]
                  }`}
                >
                  <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mb-0.5">
                    <span className="font-semibold text-slate-200">{item.agentLabel}</span>
                    <span>[{item.timestamp}]</span>
                  </div>
                  <p className="text-[11px] text-slate-300 leading-snug font-mono">
                    {item.message}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </main>
      )}

      {activeTab === 'Evaluation Reports' && (
        <main className="flex-1 p-3 overflow-y-auto">
          <Suspense
            fallback={<div className="p-4 text-sm text-slate-400">Loading evaluation…</div>}
          >
            <PageEvaluation />
          </Suspense>
        </main>
      )}

      {/* CLINICAL REPORT PREVIEW MODAL */}
      {reportModalOpen && (
        <div className="fixed inset-0 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4 z-50">
          <div className="w-full max-w-xl rounded-2xl bg-[#0E1422] border border-cyan-500/40 p-5 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3 mb-3">
              <div className="text-sm font-bold text-cyan-300">
                Clinical Evaluation Report — {metrics.patientId}
              </div>
              <button
                onClick={() => setReportModalOpen(false)}
                className="p-1 rounded hover:bg-slate-800 text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <pre className="whitespace-pre-wrap text-xs font-mono text-slate-200 bg-slate-950 p-4 rounded-xl border border-slate-800 leading-relaxed max-h-[60vh] overflow-y-auto">
              {reportText}
            </pre>
            <div className="mt-4 flex justify-end gap-2">
              <button
                onClick={() => setReportModalOpen(false)}
                className="px-4 py-2 rounded-lg text-xs font-medium bg-slate-800 text-slate-200 hover:bg-slate-700"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
