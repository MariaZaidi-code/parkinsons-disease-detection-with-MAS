import { useState, useEffect, useRef } from 'react';
import {
  Activity,
  Cpu,
  GitBranch,
  ShieldCheck,
  FileText,
  CheckCircle2,
  Download,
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
import { certaintyWords, humanizeFeature, toPlainWords } from './plain';
import MessageLog from './components/MessageLog';
import RequirementTracker from './components/RequirementTracker';
import MemoryPanels from './components/MemoryPanels';
import AskPanel from './components/AskPanel';
import ReplayPanel from './components/ReplayPanel';
import PageEvaluation from './pages/Evaluation';

const TABS = [
  'Simulation Map',
  'Multi-Agent Bus',
  'Reasoning Logs',
  'Memory & Replay',
  'Ask & Explain',
  'Evaluation Reports',
] as const;
type Tab = (typeof TABS)[number];

const TAB_LABELS: Record<Tab, string> = {
  'Simulation Map': 'Overview',
  'Multi-Agent Bus': 'Team Activity',
  'Reasoning Logs': 'Timeline',
  'Memory & Replay': 'Memory',
  'Ask & Explain': 'Ask',
  'Evaluation Reports': 'Evaluation',
};

const AGENT_STATUS_LABEL: Record<string, string> = {
  IDLE: 'Waiting',
  ACTIVE: 'Working',
  READY: 'Ready',
};

const INITIAL_AGENTS: AgentInfo[] = [
  {
    id: 'data',
    botName: 'DATA_BOT',
    title: 'DATA AGENT',
    roleSubtitle: 'Reads the voice features and looks up related library notes',
    status: 'IDLE',
    progress: 0,
    colorHex: '#00E5FF',
    accentClass: 'border-slate-300',
    metricSummary: 'Voice recording library',
  },
  {
    id: 'ml',
    botName: 'ML_BOT',
    title: 'ML AGENT',
    roleSubtitle: 'Checks the voice features against patterns from past cases',
    status: 'IDLE',
    progress: 0,
    colorHex: '#FF2A85',
    accentClass: 'border-pink-500/50 shadow-pink-500/10',
    metricSummary: 'Learned from past cases',
  },
  {
    id: 'diagnosis',
    botName: 'DIAGNOSIS AGENT',
    title: 'DIAGNOSIS AGENT',
    roleSubtitle: 'Thinks through the case step by step and reaches a verdict',
    status: 'IDLE',
    progress: 0,
    colorHex: '#8B5CF6',
    accentClass: 'border-violet-500/50 shadow-violet-500/10',
    metricSummary: 'Step-by-step reasoning',
  },
  {
    id: 'critic',
    botName: 'CRITIC AGENT',
    title: 'CRITIC AGENT',
    roleSubtitle: 'Double-checks the evidence before anything is approved',
    status: 'IDLE',
    progress: 0,
    colorHex: '#F59E0B',
    accentClass: 'border-amber-500/50 shadow-amber-500/10',
    metricSummary: 'Evidence checks',
  },
  {
    id: 'reporter',
    botName: 'REPORTER AGENT',
    title: 'REPORTER AGENT',
    roleSubtitle: 'Writes the plain-English summary report',
    status: 'IDLE',
    progress: 0,
    colorHex: '#10B981',
    accentClass: 'border-emerald-500/50 shadow-emerald-500/10',
    metricSummary: 'Summary report',
  },
];

const AGENT_LABELS: Record<AgentId, string> = {
  data: 'Data Agent',
  ml: 'ML Agent',
  diagnosis: 'Diagnosis Agent',
  critic: 'Critic Agent',
  reporter: 'Reporter Agent',
};

const INITIAL_FEED: TraceFeedEntry[] = [];

const DEFAULT_REPORT = `# No report yet

- Pick a case in the header and press **RUN**.
- The summary then appears here in plain English: what the system leaned
  toward, which voice features mattered, and whether the checker approved it.

> Teaching prototype, not a medical device.`;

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
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [metrics, setMetrics] = useState<DiagnosticMetrics>({
    patientId: '—',
    riskProbability: null,
    riskLabel: 'No run yet',
    riskSubtext: 'Pick a case above and press Run to screen it',
    cited: {},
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
  const seenMsgIds = useRef<Set<string>>(new Set());
  // True while the SSE backlog replay (sent on every (re)connect) is being
  // drained: replayed historical events must not pollute the fresh trace
  // or leave agents stuck on "Working" before anything has run.
  const suppressReplayRef = useRef(true);

  // Case list for the header selector (GET /api/cases). The backend's
  // first load can be slow (or the server may still be starting), so retry
  // for up to ~2 minutes instead of giving up with a dead Run button.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      for (let attempt = 0; attempt < 40 && !cancelled; attempt++) {
        try {
          const c = await getCases();
          if (cancelled) return;
          const list = c.cases ?? [];
          if (list.length > 0) {
            setCaseOptions(list);
            setSelectedCaseId((prev) => prev ?? list[0]?.case_id ?? null);
            return;
          }
        } catch {
          /* server not up yet — retry below */
        }
        await new Promise((r) => setTimeout(r, 3000));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Backend health + real evaluation accuracy for the header pill
  useEffect(() => {
    (async () => {
      try {
        const h = await getHealth();
        setBackendOnline(true);
        setMock(String(h.llm_mode).toLowerCase() === 'mock');
      } catch {
        setBackendOnline(false);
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
          label: it.item,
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
    suppressReplayRef.current = true;
    const replayTimer = setTimeout(() => {
      suppressReplayRef.current = false;
    }, 2000);
    const es = connectSSE(
      (ev) => {
        if (!ev) return;
        if (suppressReplayRef.current) {
          if (ev.id) seenMsgIds.current.add(ev.id);
          return;
        }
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
          // Dedupe by id: an SSE replay/reconnect must not double-count messages.
          const isNew = !ev.id || !seenMsgIds.current.has(ev.id);
          if (ev.id) seenMsgIds.current.add(ev.id);
          if (isNew) {
            setMessages((prev) => [...prev, ev as MessageItem]);
            setMetrics((m) => ({ ...m, busMessages: m.busMessages + 1 }));
          }
        }
        if (ev.type === 'event' && ev.payload) {
          setEventTick((t) => t + 1);
          const p = ev.payload;
          // Generic bus announcements ("[x -> all] (event)") carry no
          // reasoning detail — keep them out of the trace feed.
          if ((p.tag ?? '').startsWith('COMM') || !p.detail) return;
          const agentId: AgentId = isAgentId(p.agent) ? p.agent : 'diagnosis';
          const cleanDetail = String(p.detail).replace(`[${p.tag}]`, '').trim();
          const entry: TraceFeedEntry = {
            id: String(p.id ?? `ev-${Date.now()}-${Math.random()}`),
            timestamp: clockNow(),
            agentId,
            agentLabel: AGENT_LABELS[agentId],
            message: `[${p.tag}] ${cleanDetail}`,
          };
          setFeed((prev) =>
            prev.some((f) => f.id === entry.id)
              ? prev
              : [entry, ...prev].slice(0, 60),
          );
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
    return () => {
      clearTimeout(replayTimer);
      es.close();
    };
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
    suppressReplayRef.current = false;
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

  // Report text is stored as markdown; present it as plain prose.
  const plainReportText = reportText
    .replace(/^#{1,6}\s*/gm, '')
    .replace(/\*\*/g, '')
    .replace(/^>\s?/gm, '');

  const handleExportSummary = () => {
    // Plain-English summary download — no raw data dumps leave the UI.
    const blob = new Blob([plainReportText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const safeId = metrics.patientId.replace(/[^\w.-]+/g, '_');
    a.download = `${safeId}_screening_summary.txt`;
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
    data: 'border-l-teal-600',
    ml: 'border-l-rose-500',
    diagnosis: 'border-l-violet-600',
    critic: 'border-l-amber-600',
    reporter: 'border-l-emerald-600',
  };

  // Circular Gauge SVG Math
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const arcFraction = 0.75; // 270 degree gauge
  const strokeDasharray = `${circumference * arcFraction} ${circumference}`;
  const filledLength =
    circumference * arcFraction * ((metrics.riskProbability ?? 0) / 100);
  const citedEntries = Object.entries(metrics.cited).slice(0, 6);
  const activeAgents = agents.filter((a) => a.status !== 'IDLE').length;

  const visibleFeed = selectedAgentId
    ? feed.filter((f) => f.agentId === selectedAgentId)
    : feed;

  return (
    <div className="min-h-screen h-screen flex flex-col bg-[#F4F5F7] text-slate-800 font-sans overflow-hidden">
      {/* TOP HEADER BAR */}
      <header className="px-5 py-3 bg-white border-b border-slate-200 flex items-center justify-between gap-4 shrink-0">
        {/* Title */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-9 h-9 rounded-lg bg-teal-700 flex items-center justify-center shrink-0">
            <Activity className="w-4 h-4 text-white" />
          </div>
          <div className="min-w-0">
            <div className="text-[15px] font-semibold text-slate-900 leading-tight">
              Parkinson&apos;s Screening
            </div>
            <div className="text-xs text-slate-500 leading-tight hidden sm:block">
              Multi-agent voice screening · teaching prototype
            </div>
          </div>

          <div className="hidden lg:flex items-center gap-2 ml-3 text-xs text-slate-600">
            <span
              className={`w-2 h-2 rounded-full ${
                backendOnline === false
                  ? 'bg-rose-500'
                  : activeAgents > 0
                    ? 'bg-teal-600 animate-pulse'
                    : 'bg-slate-300'
              }`}
            />
            {backendOnline === false
              ? 'Server offline'
              : activeAgents > 0
                ? 'Running'
                : 'Ready — pick a case and run'}
          </div>
          {backendOnline !== false && (
            <div
              className={`hidden md:flex items-center px-2.5 py-1 rounded-full border text-[11px] ${
                mock
                  ? 'bg-amber-50 border-amber-200 text-amber-800'
                  : 'bg-emerald-50 border-emerald-200 text-emerald-800'
              }`}
            >
              {mock ? 'Library mode' : 'AI live'}
            </div>
          )}
        </div>

        {/* Navigation Tabs */}
        <nav className="hidden xl:flex items-center gap-1 h-full">
          {TABS.map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`h-full px-3 flex items-center text-[13px] font-medium border-b-2 transition ${
                activeTab === tab
                  ? 'border-teal-700 text-teal-800'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              {TAB_LABELS[tab]}
            </button>
          ))}
        </nav>

        {/* Connection status, case picker and run */}
        <div className="flex items-center gap-2.5 text-xs shrink-0">
          <span
            className={`hidden md:inline-flex px-2.5 py-1 rounded-full border ${
              backendOnline
                ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                : 'bg-slate-50 border-slate-200 text-slate-500'
            }`}
          >
            {backendOnline == null ? 'Connecting…' : backendOnline ? 'Connected' : 'Offline'}
          </span>
          {caseOptions.length > 0 ? (
            <label className="flex items-center gap-2 text-slate-600">
              <span className="hidden sm:inline font-medium">Case</span>
              <select
                value={selectedCaseId ?? ''}
                onChange={(e) => setSelectedCaseId(e.target.value || null)}
                className="bg-white border border-slate-300 rounded-lg px-2 py-1.5 text-slate-800 outline-none cursor-pointer max-w-[11rem] truncate focus:border-teal-600 focus:ring-1 focus:ring-teal-600"
                title="Select the case the pipeline will screen (the known answer stays hidden until after the run)"
              >
                {caseOptions.map((c) => (
                  <option key={c.case_id} value={c.case_id} className="bg-white text-slate-800">
                    {c.case_id}
                  </option>
                ))}
              </select>
            </label>
          ) : (
            <span className="px-2.5 py-1.5 rounded-lg bg-slate-50 border border-slate-200 text-slate-500">
              {backendOnline === false ? 'No cases (server offline)' : 'Loading cases…'}
            </span>
          )}
          <button
            onClick={handleStartSimulation}
            disabled={running || !selectedCaseId}
            className="px-4 py-2 rounded-lg text-[13px] font-semibold text-white bg-teal-700 hover:bg-teal-800 transition disabled:opacity-40 disabled:cursor-not-allowed shadow-sm"
            title="Run the screening pipeline on the selected case"
          >
            {running ? 'Running…' : !selectedCaseId ? 'Loading cases…' : 'Run'}
          </button>
        </div>
      </header>

      {/* Mobile tab strip */}
      <div className="xl:hidden flex items-center gap-1 px-3 py-2 border-b border-slate-200 bg-white overflow-x-auto shrink-0">
        {TABS.map((tab) => (
          <button
            key={tab}
            onClick={() => setActiveTab(tab)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition ${
              activeTab === tab
                ? 'bg-teal-700 text-white'
                : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            {TAB_LABELS[tab]}
          </button>
        ))}
      </div>

      {activeTab === 'Simulation Map' && (
        <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-4 p-4 overflow-y-auto lg:overflow-hidden">
          {/* Left column: the team */}
          <section className="lg:col-span-3 flex flex-col gap-2.5 overflow-y-auto pr-0.5">
            <div className="px-1">
              <div className="text-sm font-semibold text-slate-900">The team</div>
              <div className="text-xs text-slate-500">Five agents, each with one job. Click an agent to focus it.</div>
            </div>

            {agents.map((agent) => {
              const isSelected = selectedAgentId === agent.id;
              const isCurrent = activeAgentId === agent.id;
              return (
                <div
                  key={agent.id}
                  onClick={() => {
                    // Selecting an agent only highlights/filters — it never
                    // moves the camera (camera motion is explicit only).
                    setSelectedAgentId(agent.id);
                  }}
                  className={`p-3.5 rounded-xl bg-white border shadow-sm transition cursor-pointer ${
                    isSelected
                      ? 'border-teal-600 ring-1 ring-teal-600/30'
                      : isCurrent
                        ? 'border-slate-300'
                        : 'border-slate-200 hover:border-slate-300'
                  }`}
                >
                  <div className="flex items-center justify-between mb-1.5">
                    <div className="flex items-center gap-2.5">
                      <div className="w-8 h-8 rounded-lg flex items-center justify-center bg-slate-50 border border-slate-200 shrink-0">
                        {renderAgentIcon(agent.id, agent.colorHex)}
                      </div>
                      <div>
                        <div className="text-[13px] font-semibold text-slate-900 leading-tight">
                          {agent.title.charAt(0) + agent.title.slice(1).toLowerCase()}
                        </div>
                        <div className="text-[11px] text-slate-500 leading-tight">
                          {agent.metricSummary}
                        </div>
                      </div>
                    </div>
                    <span
                      className={`text-[11px] font-medium px-2 py-0.5 rounded-full ${
                        agent.status === 'READY'
                          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                          : agent.status === 'ACTIVE'
                            ? 'bg-teal-50 text-teal-800 border border-teal-200'
                            : 'bg-slate-50 text-slate-500 border border-slate-200'
                      }`}
                    >
                      {AGENT_STATUS_LABEL[agent.status] ?? agent.status}
                    </span>
                  </div>

                  <p className="text-xs text-slate-600 leading-relaxed mb-2.5">
                    {agent.roleSubtitle}
                  </p>

                  <div className="w-full h-1.5 rounded-full bg-slate-100 overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${agent.progress}%`,
                        backgroundColor: agent.colorHex,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </section>

          {/* Centre: agent simulation */}
          <section className="lg:col-span-6 flex flex-col gap-2.5 overflow-hidden">
            <div className="flex items-end justify-between px-1">
              <div>
                <div className="text-sm font-semibold text-slate-900">Agent simulation</div>
                <div className="text-xs text-slate-500">Drag to look around. Click an agent to focus it.</div>
              </div>
              <span className="text-[11px] text-slate-500">
                {selectedAgentId
                  ? `Focused: ${AGENT_LABELS[selectedAgentId]}`
                  : 'Free view'}
              </span>
            </div>

            <AgentSimulation3D
              agents={agents}
              messages={messages}
              activeAgentId={activeAgentId}
              selectedAgentId={selectedAgentId}
              isPlaying={isPlaying}
              speed={speed}
              cameraPreset={cameraPreset}
              hasStarted={hasStarted}
              isMuted={isMuted}
              onSelectAgent={(id) => {
                // Selection never forces a camera move (explicit camera
                // buttons only) — fixes the jumping-camera complaint.
                setSelectedAgentId(id);
              }}
              onTogglePlay={() => setIsPlaying((p) => !p)}
              onStartSimulation={handleStartSimulation}
              onChangeSpeed={setSpeed}
              onChangePreset={setCameraPreset}
              onToggleMute={() => setIsMuted((m) => !m)}
            />

            {/* Requirement checklist strip */}
            <div className="px-4 py-2.5 rounded-xl bg-white border border-slate-200 shadow-sm flex flex-wrap items-center justify-between gap-2 min-h-[38px]">
              {requirements.length === 0 ? (
                <span className="text-xs text-slate-500">
                  {running
                    ? 'Working — waiting for the team…'
                    : 'Start the server to load the live checklist'}
                </span>
              ) : (
                requirements.map((req) => (
                  <div key={req.id} className="flex items-center gap-1.5 text-xs text-slate-600">
                    {req.passed ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                    ) : (
                      <span className="w-3.5 h-3.5 rounded-full border border-amber-500 shrink-0 inline-block" />
                    )}
                    <span className={req.passed ? '' : 'text-amber-700'}>{req.label}</span>
                  </div>
                ))
              )}
            </div>
          </section>

          {/* Right column: result */}
          <section className="lg:col-span-3 flex flex-col gap-2.5 overflow-y-auto pl-0.5">
            <div className="px-1">
              <div className="text-sm font-semibold text-slate-900">Result</div>
              <div className="text-xs text-slate-500">What the team concluded, in plain words.</div>
            </div>

            <div className="p-4 rounded-xl bg-white border border-slate-200 shadow-sm">
              <div className="flex items-center gap-4">
                {/* Soft confidence ring */}
                <div className="relative w-24 h-24 shrink-0 flex items-center justify-center">
                  <svg className="w-full h-full -rotate-[225deg]" viewBox="0 0 128 128">
                    <circle
                      cx="64"
                      cy="64"
                      r={radius}
                      fill="none"
                      stroke="#E2E8F0"
                      strokeWidth="9"
                      strokeDasharray={strokeDasharray}
                      strokeLinecap="round"
                    />
                    <circle
                      cx="64"
                      cy="64"
                      r={radius}
                      fill="none"
                      stroke="#0F766E"
                      strokeWidth="9"
                      strokeDasharray={`${filledLength} ${circumference}`}
                      strokeLinecap="round"
                    />
                  </svg>
                  <div className="absolute inset-0 flex flex-col items-center justify-center px-2 text-center">
                    <span className="text-[13px] font-semibold text-slate-900 leading-tight">
                      {certaintyWords(metrics.riskProbability)}
                    </span>
                    <span className="text-[10px] text-slate-400 mt-0.5">
                      {metrics.riskProbability != null ? 'Confidence' : 'No run yet'}
                    </span>
                  </div>
                </div>

                <div className="min-w-0">
                  <div className="text-[15px] font-semibold text-slate-900 leading-snug">
                    {metrics.riskLabel}
                  </div>
                  <div className="text-xs text-slate-600 mt-1 leading-relaxed">
                    {metrics.riskSubtext}
                  </div>
                  {running && (
                    <div className="text-xs text-teal-700 mt-1 leading-relaxed">
                      Working on it — this can take a minute when the AI service is busy. Each step appears in the trace below as it happens.
                    </div>
                  )}
                </div>
              </div>

              {/* Voice features behind the answer — names only, no measurements */}
              <div className="mt-4 pt-3 border-t border-slate-100">
                <div className="text-xs font-semibold text-slate-700 mb-2">
                  Voice features behind this answer
                </div>
                {citedEntries.length === 0 ? (
                  <div className="text-xs text-slate-500 leading-relaxed">
                    Run a case to see which voice features mattered.
                  </div>
                ) : (
                  <div className="flex flex-wrap gap-1.5">
                    {citedEntries.map(([k]) => (
                      <span
                        key={k}
                        className="px-2.5 py-1 rounded-full bg-teal-50 border border-teal-100 text-[11px] text-teal-800"
                      >
                        {humanizeFeature(k)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Reasoning trace */}
            <div className="flex-1 p-3.5 rounded-xl bg-white border border-slate-200 shadow-sm flex flex-col min-h-[180px] overflow-hidden">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-sm font-semibold text-slate-900">Reasoning trace</span>
                {selectedAgentId && (
                  <button
                    onClick={() => setSelectedAgentId(null)}
                    className="text-xs font-medium text-teal-700 hover:text-teal-800"
                  >
                    Show all
                  </button>
                )}
              </div>
              <div className="flex-1 overflow-y-auto space-y-2 pr-1">
                {visibleFeed.length === 0 && (
                  <div className="p-3 rounded-lg bg-slate-50 border border-dashed border-slate-200 text-xs text-slate-500 leading-relaxed">
                    Nothing yet. Press <span className="font-semibold text-slate-700">Run</span> above —
                    each step of the team&apos;s thinking will appear here in plain words as it happens.
                  </div>
                )}
                {visibleFeed.map((item) => (
                  <div
                    key={item.id}
                    onClick={() => setSelectedAgentId(item.agentId)}
                    className={`p-2.5 rounded-lg bg-slate-50 border border-slate-200 border-l-2 ${
                      traceBorderColor[item.agentId]
                    } cursor-pointer hover:bg-white transition`}
                  >
                    <div className="flex items-center justify-between text-[11px] text-slate-400 mb-0.5">
                      <span className="font-semibold text-slate-700">{item.agentLabel}</span>
                      <span>{item.timestamp}</span>
                    </div>
                    <p className="text-xs text-slate-600 leading-relaxed">{toPlainWords(item.message)}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Report actions */}
            <div className="flex flex-col gap-2">
              <button
                onClick={() => setReportModalOpen(true)}
                className="w-full py-2.5 px-4 rounded-lg text-[13px] font-semibold text-white bg-teal-700 hover:bg-teal-800 transition shadow-sm flex items-center justify-center gap-2"
              >
                <CheckCircle2 className="w-4 h-4" />
                View summary report
              </button>
              <button
                onClick={handleExportSummary}
                className="w-full py-2.5 px-4 rounded-lg text-[13px] font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 transition shadow-sm flex items-center justify-center gap-2"
              >
                <Download className="w-4 h-4" />
                Download summary
              </button>
            </div>
          </section>
        </main>
      )}

      {activeTab === 'Multi-Agent Bus' && (
        <main className="flex-1 p-4 overflow-hidden">
          <div className="h-full max-w-5xl mx-auto w-full rounded-xl bg-white border border-slate-200 shadow-sm p-5 overflow-hidden flex flex-col">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <div className="text-[15px] font-semibold text-slate-900">Team activity</div>
                <div className="text-xs text-slate-500">How the agents handed work to each other, as it happened.</div>
              </div>
              <span className="text-[11px] px-2.5 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800">
                Live
              </span>
            </div>
            <div className="flex-1 overflow-y-auto pr-1">
              <MessageLog messages={messages} />
            </div>
          </div>
        </main>
      )}

      {activeTab === 'Memory & Replay' && (
        <main className="flex-1 p-4 overflow-y-auto">
          <div className="max-w-6xl mx-auto w-full space-y-5">
            <div className="px-1">
              <div className="text-[15px] font-semibold text-slate-900">Checks, memory and past reports</div>
              <div className="text-xs text-slate-500">Everything updates live as runs complete.</div>
            </div>
            <RequirementTracker refreshToken={eventTick} />
            <MemoryPanels />
            <ReplayPanel />
          </div>
        </main>
      )}

      {activeTab === 'Ask & Explain' && (
        <main className="flex-1 p-4 overflow-y-auto">
          <div className="max-w-3xl mx-auto w-full rounded-xl bg-white border border-slate-200 shadow-sm p-6">
            <AskPanel caseId={selectedCaseId} caseRunning={running} />
          </div>
        </main>
      )}

      {activeTab === 'Reasoning Logs' && (
        <main className="flex-1 p-4 overflow-hidden">
          <div className="h-full max-w-5xl mx-auto w-full rounded-xl bg-white border border-slate-200 shadow-sm p-5 overflow-hidden flex flex-col">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <div className="text-[15px] font-semibold text-slate-900">Reasoning timeline</div>
                <div className="text-xs text-slate-500">Every step the team took, in order.</div>
              </div>
              <span className="text-[11px] px-2.5 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-emerald-800">
                Live
              </span>
            </div>
            <div className="flex-1 overflow-y-auto space-y-2 pr-1">
              {feed.length === 0 && (
                <div className="p-4 rounded-lg bg-slate-50 border border-dashed border-slate-200 text-sm text-slate-500 leading-relaxed">
                  The timeline is empty because nothing has run yet. Press{' '}
                  <span className="font-semibold text-slate-700">Run</span> above —
                  each step appears here in order, in plain words.
                </div>
              )}
              {feed.map((item) => (
                <div
                  key={item.id}
                  className={`p-3 rounded-lg bg-slate-50 border border-slate-200 border-l-2 ${
                    traceBorderColor[item.agentId]
                  }`}
                >
                  <div className="flex items-center justify-between text-[11px] text-slate-400 mb-0.5">
                    <span className="font-semibold text-slate-700">{item.agentLabel}</span>
                    <span>{item.timestamp}</span>
                  </div>
                  <p className="text-xs text-slate-600 leading-relaxed">
                    {toPlainWords(item.message)}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </main>
      )}

      {activeTab === 'Evaluation Reports' && (
        <main className="flex-1 p-3 overflow-y-auto">
          <PageEvaluation />
        </main>
      )}

      {/* Summary report modal */}
      {reportModalOpen && (
        <div className="fixed inset-0 bg-slate-900/50 flex items-center justify-center p-4 z-50">
          <div className="w-full max-w-xl rounded-xl bg-white border border-slate-200 p-6 shadow-xl">
            <div className="flex items-start justify-between border-b border-slate-100 pb-3 mb-4">
              <div>
                <div className="text-[15px] font-semibold text-slate-900">Summary report</div>
                <div className="text-xs text-slate-500">Case {metrics.patientId}</div>
              </div>
              <button
                onClick={() => setReportModalOpen(false)}
                className="p-1.5 rounded-lg hover:bg-slate-100 text-slate-400 hover:text-slate-700"
                aria-label="Close"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <pre className="whitespace-pre-wrap text-[13px] text-slate-700 bg-slate-50 p-4 rounded-lg border border-slate-200 leading-relaxed max-h-[60vh] overflow-y-auto">
              {plainReportText}
            </pre>
            <div className="mt-4 flex justify-end gap-2">
              <button
                onClick={() => setReportModalOpen(false)}
                className="px-4 py-2 rounded-lg text-[13px] font-medium text-white bg-teal-700 hover:bg-teal-800"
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
