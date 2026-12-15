import { useState, useEffect, useRef, type ReactNode } from 'react';
import { Activity, Download, AlertTriangle, RefreshCw } from 'lucide-react';
import {
  AgentId,
  AgentInfo,
  AgentStatus,
  CameraPreset,
  CaseItem,
  DiagnosticMetrics,
  MessageItem,
  TraceFeedEntry,
} from './types';
import { AgentSimulation3D } from './components/AgentSimulation3D';
import {
  triggerBackendRun,
  getCases,
  getHealth,
  getResults,
  getLLMStatus,
  connectSSE,
  RunError,
} from './api';
import MessageLog from './components/MessageLog';
import RequirementTracker from './components/RequirementTracker';
import MemoryPanels from './components/MemoryPanels';
import AskPanel from './components/AskPanel';
import ReplayPanel from './components/ReplayPanel';
import PageEvaluation from './pages/Evaluation';

const VIEWS = [
  { id: 'overview', label: 'Overview' },
  { id: 'past', label: 'Past results' },
  { id: 'ask', label: 'Ask a question' },
  { id: 'performance', label: 'Performance report' },
  { id: 'technical', label: 'Technical details' },
] as const;
type ViewId = (typeof VIEWS)[number]['id'];

const INITIAL_AGENTS: AgentInfo[] = [
  {
    id: 'data',
    botName: 'LISTENER',
    title: 'Listener',
    roleSubtitle: 'Reads the voice recording',
    status: 'IDLE',
    progress: 0,
    colorHex: '#00E5FF',
    accentClass: 'border-cyan-500/50 shadow-cyan-500/10',
    metricSummary: 'Voice input',
  },
  {
    id: 'ml',
    botName: 'PATTERN FINDER',
    title: 'Pattern Finder',
    roleSubtitle: 'Compares with known cases',
    status: 'IDLE',
    progress: 0,
    colorHex: '#FF2A85',
    accentClass: 'border-pink-500/50 shadow-pink-500/10',
    metricSummary: 'Known voice examples',
  },
  {
    id: 'diagnosis',
    botName: 'DECISION MAKER',
    title: 'Decision Maker',
    roleSubtitle: 'Combines everything into one answer',
    status: 'IDLE',
    progress: 0,
    colorHex: '#8B5CF6',
    accentClass: 'border-violet-500/50 shadow-violet-500/10',
    metricSummary: 'Combined check',
  },
  {
    id: 'critic',
    botName: 'CHECKER',
    title: 'Checker',
    roleSubtitle: 'Double-checks before anything is shared',
    status: 'IDLE',
    progress: 0,
    colorHex: '#F59E0B',
    accentClass: 'border-amber-500/50 shadow-amber-500/10',
    metricSummary: 'Double-check',
  },
  {
    id: 'reporter',
    botName: 'WRITER',
    title: 'Writer',
    roleSubtitle: 'Writes the report in plain words',
    status: 'IDLE',
    progress: 0,
    colorHex: '#10B981',
    accentClass: 'border-emerald-500/50 shadow-emerald-500/10',
    metricSummary: 'Report',
  },
];

const AGENT_LABELS: Record<AgentId, string> = {
  data: 'Listener',
  ml: 'Pattern Finder',
  diagnosis: 'Decision Maker',
  critic: 'Checker',
  reporter: 'Writer',
};

/** Plain-language names shown to non-programmers (display only). */
const TEAM: { id: AgentId; name: string; what: string; color: string }[] = [
  { id: 'data', name: 'Listener', what: 'Reads the voice recording', color: '#00E5FF' },
  { id: 'ml', name: 'Pattern Finder', what: 'Compares with known cases', color: '#FF2A85' },
  { id: 'diagnosis', name: 'Decision Maker', what: 'Combines everything into one answer', color: '#8B5CF6' },
  { id: 'critic', name: 'Checker', what: 'Double-checks before anything is shared', color: '#F59E0B' },
  { id: 'reporter', name: 'Writer', what: 'Writes the report in plain words', color: '#10B981' },
];

function plainStatus(s: AgentStatus): string {
  if (s === 'IDLE') return 'Waiting';
  if (s === 'READY') return 'Done';
  return 'Working';
}

const DEFAULT_REPORT = `# Voice check report

No check has been run yet.

- Choose a recording above and press **Start check**.
- After the check the written report appears here, ready to download.

> Research prototype for decision support. Not a medical device.
`;

const TRACE_BORDER: Record<AgentId, string> = {
  data: 'border-l-cyan-400',
  ml: 'border-l-pink-500',
  diagnosis: 'border-l-violet-500',
  critic: 'border-l-amber-400',
  reporter: 'border-l-emerald-400',
};

function isAgentId(v: unknown): v is AgentId {
  return v === 'data' || v === 'ml' || v === 'diagnosis' || v === 'critic' || v === 'reporter';
}

function clockNow(): string {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}:${String(
    d.getSeconds(),
  ).padStart(2, '0')}`;
}

// Translate technical biomarker names into plain words for non-technical readers.
function plainBiomarkerName(key: string): string {
  const k = key.toLowerCase();
  if (k.includes('jitter') || k.includes('ppq') || k.includes('rap')) return 'Voice pitch jitter';
  if (k.includes('shimmer') || k.includes('apq')) return 'Voice loudness shimmer';
  if (k.includes('ppe')) return 'Voice signal quality';
  if (k.includes('hnr')) return 'Voice clarity';
  if (k.includes('fond') || k.includes('fo(')) return 'Average voice pitch';
  if (k.includes('fhi')) return 'Highest voice pitch';
  if (k.includes('flo')) return 'Lowest voice pitch';
  if (k.includes('mdvp')) return 'Voice measure';
  if (k.includes('spread') || k.includes('d2') || k.includes('dda')) return 'Voice pattern spread';
  if (k.includes('rnea') || k.includes('rpde')) return 'Voice rhythm pattern';
  return key.replace(/[_:]/g, ' ');
}

function PageHeading({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <div>
      <h1 className="text-[32px] font-bold leading-tight text-white">{title}</h1>
      <p className="mt-1.5 text-[15px] text-slate-400">{subtitle}</p>
    </div>
  );
}

function Card({ title, children, className = '' }: { title?: string; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-2xl border border-slate-800 bg-[#0E1422] p-6 ${className}`}>
      {title && <h2 className="mb-4 text-lg font-semibold text-white">{title}</h2>}
      {children}
    </section>
  );
}

function TraceList({ feed, limit }: { feed: TraceFeedEntry[]; limit?: number }) {
  const items = limit ? feed.slice(0, limit) : feed;
  if (items.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-700 p-4 text-sm text-slate-500">
        Nothing recorded yet. Press Start check and every step appears here.
      </div>
    );
  }
  return (
    <div className="space-y-2">
      {items.map((item) => (
        <div
          key={item.id}
          className={`rounded-lg border border-slate-800/80 border-l-2 bg-slate-950/90 p-2.5 ${TRACE_BORDER[item.agentId]}`}
        >
          <div className="mb-0.5 flex items-center justify-between font-mono text-[10px] text-slate-400">
            <span className="font-semibold text-slate-200">{item.agentLabel}</span>
            <span>[{item.timestamp}]</span>
          </div>
          <p className="text-xs leading-snug text-slate-300">{item.message}</p>
        </div>
      ))}
    </div>
  );
}

export function App() {
  const [view, setView] = useState<ViewId>('overview');
  const [agents, setAgents] = useState<AgentInfo[]>(INITIAL_AGENTS);
  const [feed, setFeed] = useState<TraceFeedEntry[]>([]);
  const [messages, setMessages] = useState<MessageItem[]>([]);
  const [eventTick, setEventTick] = useState(0);
  const [mock, setMock] = useState(false);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [fps, setFps] = useState(60);
  const [metrics, setMetrics] = useState<DiagnosticMetrics>({
    patientId: '—',
    riskProbability: null,
    riskLabel: 'No result yet',
    riskSubtext: 'Choose a recording and press Start check to see the result.',
    cited: {},
    busMessages: 0,
    accuracyPct: null,
    provider: null,
    fallback_used: false,
    reason: null,
  });

  const [selectedAgentId, setSelectedAgentId] = useState<AgentId | null>(null);
  const [activeAgentId, setActiveAgentId] = useState<AgentId | null>('diagnosis');
  const [hasStarted, setHasStarted] = useState<boolean>(false);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('isometric');
  const [reportText, setReportText] = useState<string>(DEFAULT_REPORT);
  const [running, setRunning] = useState(false);
  const [caseOptions, setCaseOptions] = useState<CaseItem[]>([]);
  const [selectedCaseId, setSelectedCaseId] = useState<string | null>(null);
  const [runError, setRunError] = useState<{ kind: string; message: string; onRetry: () => void } | null>(null);
  const [fallbackInfo, setFallbackInfo] = useState<{ provider: string | null; fallback_used: boolean; reason: string | null }>({
    provider: null,
    fallback_used: false,
    reason: null,
  });
  const seenMsgIds = useRef<Set<string>>(new Set());

  // Case list for the Recording dropdown (GET /api/cases)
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

  // Backend health + real evaluation accuracy for the technical view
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
        /* backend offline */
      }
    })();
  }, []);

  // Poll LLM status for provider/cooldown/fallback info (cheap, probe=0).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const st = await getLLMStatus(0);
        if (cancelled) return;
        setFallbackInfo({
          provider: st.last_provider ?? null,
          fallback_used: Boolean(st.last_fallback),
          reason: st.last_reason ?? null,
        });
      } catch {
        /* status endpoint unavailable — keep previous values */
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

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
          const agentId: AgentId = isAgentId(p.agent) ? p.agent : 'diagnosis';
          // Strip technical tags like [STOP:], [REASON:], [COORD:] from visible text.
          const raw = String(p.detail ?? '');
          const clean = raw
            .replace(/\[[^\]]+\]\s*/g, '')
            .replace(/^(COMM|COORD|OBSERVE|REASON|LOOP|STOP|ADAPTATION|MEMORY|HALLUC|RAG|VOTE|CRITIC|REVISION):?\s*/i, '');
          const entry: TraceFeedEntry = {
            id: String(p.id ?? `ev-${Date.now()}-${Math.random()}`),
            timestamp: clockNow(),
            agentId,
            agentLabel: AGENT_LABELS[agentId],
            message: clean || p.detail,
          };
          setFeed((prev) =>
            prev.some((f) => f.id === entry.id) ? prev : [entry, ...prev].slice(0, 60),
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
    return () => es.close();
  }, []);

  // Cycle the highlighted agent while the diorama is animating
  useEffect(() => {
    const order: AgentId[] = ['data', 'ml', 'diagnosis', 'critic', 'reporter'];
    let idx = 0;
    const interval = setInterval(() => {
      idx = (idx + 1) % order.length;
      setActiveAgentId(order[idx] ?? 'diagnosis');
    }, 2600);
    return () => clearInterval(interval);
  }, []);

  const handleStartSimulation = async () => {
    if (running || !selectedCaseId) return;
    setHasStarted(true);
    setRunning(true);
    setRunError(null);
    setReportText(DEFAULT_REPORT);
    try {
      const live = await triggerBackendRun('tot', selectedCaseId);
      if (live) {
        setMetrics((m) => ({ ...m, ...live.metrics }));
        // Fetch honest provider/fallback info from the backend after the run.
        try {
          const st = await getLLMStatus(0);
          setFallbackInfo({
            provider: st.last_provider ?? null,
            fallback_used: Boolean(st.last_fallback),
            reason: st.last_reason ?? null,
          });
        } catch {
          setFallbackInfo({
            provider: live.metrics.provider ?? null,
            fallback_used: Boolean(live.metrics.fallback_used),
            reason: live.metrics.reason ?? null,
          });
        }
        if (live.traces.length > 0) setFeed(live.traces);
        setReportText(live.reportMarkdown);
        setAgents((prev) => prev.map((a) => ({ ...a, progress: 100, status: 'READY' as const })));
      } else {
        setFeed((prev) =>
          [
            {
              id: `run-${Date.now()}`,
              timestamp: clockNow(),
              agentId: 'diagnosis' as const,
              agentLabel: 'Checking team',
              message: 'We could not reach the checking service. Please make sure it is running and try again.',
            },
            ...prev,
          ].slice(0, 60),
        );
      }
    } catch (exc: any) {
      if (exc instanceof RunError) {
        setRunError({
          kind: exc.kind,
          message: exc.message,
          onRetry: () => handleStartSimulation(),
        });
      } else {
        setRunError({
          kind: "unknown",
          message: String(exc?.message ?? "The check could not be completed. Please try again."),
          onRetry: () => handleStartSimulation(),
        });
      }
      setFeed((prev) =>
        [
          {
            id: `run-${Date.now()}`,
            timestamp: clockNow(),
            agentId: 'diagnosis' as const,
            agentLabel: 'Checking team',
            message: 'The check did not complete. Please try again.',
          },
          ...prev,
        ].slice(0, 60),
      );
    } finally {
      setRunning(false);
    }
  };

  const handleDownloadReport = () => {
    const blob = new Blob([reportText], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const safeId = metrics.patientId.replace(/[^\w.-]+/g, '_');
    a.href = url;
    a.download = `${safeId}_voice_check_report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportEhr = () => {
    const payload = { exportedAt: new Date().toISOString(), metrics, agents, traces: feed };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const safeId = metrics.patientId.replace(/[^\w.-]+/g, '_');
    a.download = `${safeId}_mas_ehr_export.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const selectedCase = caseOptions.find((c) => c.case_id === selectedCaseId);
  const recordingName = selectedCase?.recording_id?.split('::').pop() ?? selectedCaseId ?? '';

  // Circular Gauge SVG Math (same gauge as before)
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const arcFraction = 0.75; // 270 degree gauge
  const strokeDasharray = `${circumference * arcFraction} ${circumference}`;
  const risk = metrics.riskProbability;
  const filledLength = circumference * arcFraction * ((risk ?? 0) / 100);
  const riskWord = risk == null ? null : risk < 34 ? 'Low' : risk < 67 ? 'Moderate' : 'High';
  const citedEntries = Object.entries(metrics.cited).slice(0, 6);

  const resultHeadline =
    running
      ? 'Checking the recording…'
      : riskWord == null
        ? 'No result yet'
        : riskWord === 'High'
          ? "Possible Parkinson's signs"
          : riskWord === 'Moderate'
            ? 'Some unclear signs'
            : 'No strong signs';

  const resultSentences: string[] = running
    ? [`Checking recording ${recordingName}…`, 'Your AI team is working through it now.']
    : riskWord == null
      ? ['Choose a recording above and press Start check.', 'The result will appear here in plain words.']
      : [
          `We listened to recording ${recordingName} with five AI helpers.`,
          riskWord === 'High'
            ? "The voice pattern looks a lot like the Parkinson's examples the system learned from."
            : riskWord === 'Moderate'
              ? "The voice pattern is mixed: some parts look like Parkinson's examples, some look healthy."
              : 'The voice pattern looks closer to the healthy examples the system learned from.',
          'The Checker double-checked the answer. This is a research prototype, not a diagnosis.',
        ];

  return (
    <div className="flex min-h-screen flex-col bg-[#080C14] font-sans text-slate-100">
      {/* HEADER */}
      <header className="border-b border-slate-800/90 bg-[#0B101B]">
        <div className="mx-auto flex h-16 max-w-[1240px] items-center justify-between gap-4 px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-400/40 bg-gradient-to-br from-cyan-500/20 to-violet-600/30 shadow-[0_0_15px_rgba(0,229,255,0.2)]">
              <Activity className="h-4 w-4 text-cyan-300" />
            </div>
            <div className="text-base font-bold tracking-wide text-white">Parkinson&apos;s MAS</div>
          </div>
          <div className="flex items-center gap-4">
            <span className="hidden items-center gap-2 text-sm text-slate-400 sm:flex">
              <span
                className={`h-2 w-2 rounded-full ${
                  backendOnline === false ? 'bg-rose-400' : 'bg-emerald-400'
                }`}
              />
              {backendOnline === false ? 'Offline' : 'Connected'}
            </span>
            <label className="flex items-center gap-2 text-sm text-slate-400">
              Page
              <select
                value={view}
                onChange={(e) => setView(e.target.value as ViewId)}
                className="h-11 min-w-[180px] cursor-pointer rounded-xl border border-slate-700 bg-[#0E1422] px-3 text-sm text-slate-100 outline-none focus:border-cyan-400/60"
              >
                {VIEWS.map((v) => (
                  <option key={v.id} value={v.id} className="bg-slate-900">
                    {v.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>
      </header>

      {/* MAIN */}
      <main className="mx-auto w-full max-w-[1240px] flex-1 px-6 py-8">
        {view === 'overview' && (
          <div className="space-y-8">
            <PageHeading
              title="Check a voice recording"
              subtitle="Choose one recording, start the check, and your AI team will explain the result in plain words."
            />

            {/* Controls */}
            <div className="flex flex-wrap items-end gap-4">
              <label className="flex min-w-[280px] flex-1 flex-col gap-2 text-sm text-slate-300 sm:max-w-md">
                Recording
                <select
                  value={selectedCaseId ?? ''}
                  onChange={(e) => setSelectedCaseId(e.target.value || null)}
                  disabled={caseOptions.length === 0}
                  className="h-11 w-full cursor-pointer rounded-xl border border-slate-700 bg-[#0E1422] px-3 text-[15px] text-slate-100 outline-none focus:border-cyan-400/60 disabled:opacity-50"
                >
                  {caseOptions.length === 0 && (
                    <option value="">
                      {backendOnline === false ? 'No recordings (server offline)' : 'Loading recordings…'}
                    </option>
                  )}
                  {caseOptions.map((c) => (
                    <option key={c.case_id} value={c.case_id} className="bg-slate-900">
                      {c.recording_id}
                    </option>
                  ))}
                </select>
              </label>
              <button
                onClick={handleStartSimulation}
                disabled={running || !selectedCaseId}
                className="h-11 rounded-xl bg-gradient-to-r from-cyan-500 via-blue-600 to-violet-600 px-8 text-[15px] font-semibold text-white transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {running ? 'Checking…' : 'Start check'}
              </button>
            </div>

            {/* Friendly error card (shown only when a run fails) */}
            {runError && (
              <Card className="flex flex-col">
                <div className="flex items-start gap-3 rounded-xl border border-rose-500/40 bg-rose-950/40 p-4">
                  <span className="mt-0.5 h-5 w-5 shrink-0 text-rose-400">
                    <AlertTriangle />
                  </span>
                  <div>
                    <div className="text-sm font-semibold text-rose-200">
                      {runError.kind === "service_busy"
                        ? "The AI service is busy right now."
                        : runError.kind === "unreachable"
                          ? "Backend unreachable."
                          : "Something went wrong."}
                    </div>
                    <div className="mt-1 text-sm text-rose-100">{runError.message}</div>
                  </div>
                </div>
                <button
                  onClick={runError.onRetry}
                  className="mt-3 flex h-11 w-full items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-900 text-sm font-semibold text-slate-200 transition hover:border-cyan-400/50 hover:text-white"
                >
                  <RefreshCw className="h-4 w-4" />
                  Try again
                </button>
              </Card>
            )}

            {/* 3-step strip */}
            <ol className="grid gap-3 sm:grid-cols-3">
              {['Choose a recording', 'Press Start check', 'Read the result and ask questions'].map(
                (step, i) => (
                  <li
                    key={step}
                    className="flex items-center gap-3 rounded-xl border border-slate-800 bg-[#0B101B] px-4 py-3"
                  >
                    <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-cyan-400/30 bg-cyan-500/15 text-sm font-bold text-cyan-300">
                      {i + 1}
                    </span>
                    <span className="text-sm text-slate-300">{step}</span>
                  </li>
                ),
              )}
            </ol>

            {/* HERO: scene + result */}
            <div className="grid items-stretch gap-6 lg:grid-cols-[minmax(0,1.7fr)_minmax(0,1fr)]">
              <Card className="flex flex-col !p-4">
                <div className="mb-3 flex items-center justify-between gap-3 px-2">
                  <h2 className="text-lg font-semibold text-white">Live view</h2>
                  <span className="text-sm text-slate-500">
                    {running ? 'The team is working' : hasStarted ? 'Last check finished' : 'Ready to start'}
                  </span>
                </div>
                <div className="h-[500px] min-h-[380px] flex-1 overflow-hidden rounded-xl">
                  <AgentSimulation3D
                    agents={agents}
                    activeAgentId={activeAgentId}
                    selectedAgentId={selectedAgentId}
                    isPlaying={true}
                    speed={1}
                    cameraPreset={cameraPreset}
                    onSelectAgent={(id) => setSelectedAgentId(id)}
                    onChangePreset={setCameraPreset}
                    onFps={setFps}
                  />
                </div>
              </Card>

              {/* RESULT CARD */}
              <Card title="Result" className="flex flex-col">
                <div className="flex items-center gap-5">
                  <div className="relative flex h-32 w-32 shrink-0 items-center justify-center">
                    <svg className="h-full w-full -rotate-[225deg]" viewBox="0 0 128 128">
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
                      <span className="text-xl font-extrabold text-white">{riskWord ?? '—'}</span>
                      <span className="mt-0.5 text-[10px] text-slate-400">risk level</span>
                    </div>
                  </div>
                  <div>
                    <div className="text-lg font-semibold leading-snug text-white">{resultHeadline}</div>
                    {hasStarted && !running && (
                      <div className="mt-1 text-sm text-slate-400">Recording checked</div>
                    )}
                  </div>
                </div>

                <ul className="mt-5 space-y-2 text-[15px] leading-relaxed text-slate-300">
                  {resultSentences.map((s) => (
                    <li key={s} className="flex gap-2">
                      <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-slate-600" />
                      {s}
                    </li>
                  ))}
                </ul>

                {/* Honest fallback / demo-mode note */}
                {hasStarted && !running && fallbackInfo.provider && (
                  <div className="mt-4 rounded-lg border border-slate-700/60 bg-slate-900/60 p-3">
                    <div className="flex items-start gap-2">
                      <span className="mt-0.5 h-4 w-4 shrink-0">
                        {fallbackInfo.provider === "mock" ? (
                          <span className="text-amber-400">⚠</span>
                        ) : (
                          <span className="text-cyan-400">🔄</span>
                        )}
                      </span>
                      <div className="text-xs leading-relaxed">
                        {fallbackInfo.provider === "mock"
                          ? <span className="text-amber-300">Sample answer (no live AI model was used).</span>
                          : fallbackInfo.fallback_used
                            ? <span className="text-cyan-300">Answered by a backup helper.</span>
                            : <span className="text-emerald-300">Answered by the live AI model.</span>}
                      </div>
                    </div>
                  </div>
                )}

                <button
                  onClick={handleDownloadReport}
                  disabled={!hasStarted}
                  className="mt-6 flex h-11 w-full items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-900 text-sm font-semibold text-slate-200 transition hover:border-cyan-400/50 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Download className="h-4 w-4" />
                  Download report
                </button>
              </Card>
            </div>

            {/* Team + quick ask */}
            <div className="grid gap-6 lg:grid-cols-2">
              <Card title="Your AI team">
                <div className="divide-y divide-slate-800/70">
                  {TEAM.map((member) => {
                    const agent = agents.find((a) => a.id === member.id);
                    const status = plainStatus(agent?.status ?? 'IDLE');
                    const progress = agent?.progress ?? 0;
                    return (
                      <div key={member.id} className="flex items-center gap-3 py-3 first:pt-0 last:pb-0">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ backgroundColor: member.color, boxShadow: `0 0 8px ${member.color}88` }}
                        />
                        <div className="w-40 shrink-0">
                          <div className="text-[15px] font-medium text-slate-100">{member.name}</div>
                          <div className="text-xs text-slate-500">{member.what}</div>
                        </div>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-900">
                          <div
                            className="h-full rounded-full transition-all duration-500"
                            style={{ width: `${progress}%`, backgroundColor: member.color }}
                          />
                        </div>
                        <div
                          className="w-16 shrink-0 text-right text-sm"
                          style={{ color: status === 'Working' ? member.color : undefined }}
                        >
                          {status}
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Experts dropdown: how each helper contributed */}
                <details className="group mt-4 rounded-xl border border-slate-800 bg-[#0B101B]">
                  <summary className="flex h-11 cursor-pointer list-none items-center justify-between px-4 text-sm text-slate-400 transition hover:text-slate-200">
                    How each helper contributed
                    <span className="text-xs text-slate-500 group-open:hidden">Open</span>
                    <span className="hidden text-xs text-slate-500 group-open:inline">Close</span>
                  </summary>
                  <div className="space-y-4 border-t border-slate-800 p-4">
                    <div className="text-xs text-slate-500">
                      {TEAM.map((m) => `${m.name} — ${m.what}`).join('  •  ')}
                    </div>
                    <div>
                      <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
                        Voice measurements that mattered
                      </div>
                      {citedEntries.length === 0 ? (
                        <div className="text-xs text-slate-500">None yet — run a check first.</div>
                      ) : (
                        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                          {citedEntries.map(([k, v]) => (
                            <div key={k} className="rounded-lg border border-slate-800 bg-slate-950 p-2">
                              <div className="truncate text-[10px] uppercase text-slate-500" title={plainBiomarkerName(k)}>
                                {plainBiomarkerName(k)}
                              </div>
                              <div className="mt-0.5 font-mono text-xs font-bold text-cyan-300">{v}</div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                    <div>
                      <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
                        Latest steps
                      </div>
                      <TraceList feed={feed} limit={6} />
                    </div>
                    <button
                      onClick={handleExportEhr}
                      className="h-11 w-full rounded-xl border border-slate-700 bg-slate-900 text-sm font-semibold text-slate-200 transition hover:border-cyan-400/50 hover:text-white"
                    >
                      Save run details
                    </button>
                  </div>
                </details>
              </Card>

              <Card title="Ask a question">
                <AskPanel
                  caseId={selectedCaseId}
                  caseRunning={running}
                  compact
                  onOpenFull={() => setView('ask')}
                />
              </Card>
            </div>
          </div>
        )}

        {view === 'past' && (
          <div className="space-y-6">
            <PageHeading
              title="Past checks"
              subtitle="Reports from earlier checks, saved for replay."
            />
            <ReplayPanel />
          </div>
        )}

        {view === 'ask' && (
          <div className="space-y-6">
            <PageHeading
              title="Ask a question"
              subtitle="Ask about voice signs, the AI team, or the recording you selected."
            />
            <Card>
              <AskPanel caseId={selectedCaseId} caseRunning={running} />
            </Card>
          </div>
        )}

        {view === 'performance' && (
          <div className="space-y-6">
            <PageHeading
              title="How each check method scored"
              subtitle="How well each reasoning approach did on test recordings."
            />
            <PageEvaluation />
          </div>
        )}

        {view === 'technical' && (
          <div className="space-y-6">
            <PageHeading
              title="Behind the scenes"
              subtitle="How the AI helpers worked together during the last check."
            />
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { k: 'Connection', v: backendOnline === false ? 'Offline' : 'Connected' },
                { k: 'Answer style', v: mock ? 'Sample answers' : 'Live AI answers' },
                { k: 'Team messages', v: String(metrics.busMessages) },
                { k: 'Scene smoothness', v: `${fps} frames/sec` },
              ].map((s) => (
                <div key={s.k} className="rounded-2xl border border-slate-800 bg-[#0E1422] p-4">
                  <div className="text-xs uppercase tracking-wide text-slate-500">{s.k}</div>
                  <div className="mt-1 text-lg font-semibold text-slate-100">{s.v}</div>
                </div>
              ))}
            </div>

            <Card title="Team messages">
              <div className="h-[380px]">
                <MessageLog messages={messages} />
              </div>
            </Card>

            <Card title="Step-by-step log">
              <TraceList feed={feed} />
            </Card>

            <Card title="Requirement checks">
              <RequirementTracker refreshToken={eventTick} />
            </Card>

            <Card title="Case memory">
              <MemoryPanels />
            </Card>
          </div>
        )}
      </main>

      {/* FOOTER */}
      <footer className="border-t border-slate-800/70">
        <div className="mx-auto max-w-[1240px] px-6 py-6 text-center text-sm text-slate-500">
          Research prototype for decision support. Not a medical device.
        </div>
      </footer>
    </div>
  );
}

export default App;
