import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Play, Pause, FastForward, RotateCcw, Maximize2, Compass, Volume2, VolumeX } from 'lucide-react';
import { AgentId, AgentInfo, CameraPreset, MessageItem } from '../types';

interface AgentSimulation3DProps {
  agents: AgentInfo[];
  /** Live bus messages — each new agent-to-agent message fires a packet. */
  messages?: MessageItem[];
  activeAgentId: AgentId | null;
  selectedAgentId: AgentId | null;
  isPlaying: boolean;
  speed: number;
  cameraPreset: CameraPreset;
  hasStarted: boolean;
  isMuted: boolean;
  onSelectAgent: (id: AgentId | null) => void;
  onTogglePlay: () => void;
  onStartSimulation: () => void;
  onChangeSpeed: (speed: number) => void;
  onChangePreset: (preset: CameraPreset) => void;
  onToggleMute: () => void;
  onFps?: (fps: number) => void;
}

const AGENT_POSITIONS: Record<AgentId, THREE.Vector3> = {
  data: new THREE.Vector3(-4.2, 0, 2.8),
  ml: new THREE.Vector3(-3.0, 0, -2.6),
  diagnosis: new THREE.Vector3(0.0, 0, 0.0),
  critic: new THREE.Vector3(3.6, 0, -1.6),
  reporter: new THREE.Vector3(3.2, 0, 2.8),
};

const SENDER_COLORS: Record<AgentId, string> = {
  data: '#00E5FF',
  ml: '#FF2A85',
  diagnosis: '#8B5CF6',
  critic: '#F59E0B',
  reporter: '#10B981',
};

const ROUTES: [AgentId, AgentId, string][] = [
  ['data', 'ml', '#00E5FF'],
  ['ml', 'diagnosis', '#FF2A85'],
  ['diagnosis', 'critic', '#8B5CF6'],
  ['critic', 'reporter', '#F59E0B'],
  ['data', 'diagnosis', '#38BDF8'],
  ['diagnosis', 'reporter', '#10B981'],
];

export const AgentSimulation3D: React.FC<AgentSimulation3DProps> = ({
  agents,
  messages,
  activeAgentId,
  selectedAgentId,
  isPlaying,
  speed,
  cameraPreset,
  hasStarted,
  isMuted,
  onSelectAgent,
  onTogglePlay,
  onStartSimulation,
  onChangeSpeed,
  onChangePreset,
  onToggleMute,
  onFps,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const labelRefs = useRef<Record<AgentId, HTMLDivElement | null>>({
    data: null,
    ml: null,
    diagnosis: null,
    critic: null,
    reporter: null,
  });
  const [webglFailed, setWebglFailed] = useState(false);

  // Mutable refs for animation loop without rebuilding Three.js scene
  const stateRef = useRef({
    isPlaying,
    speed,
    activeAgentId,
    selectedAgentId,
    cameraPreset,
    onFps,
  });
  stateRef.current = { isPlaying, speed, activeAgentId, selectedAgentId, cameraPreset, onFps };

  // Stable callback ref so the scene effect runs once (an inline onSelectAgent
  // would otherwise rebuild the whole Three.js scene on every App re-render).
  const onSelectRef = useRef(onSelectAgent);
  onSelectRef.current = onSelectAgent;

  const targetCamPos = useRef(new THREE.Vector3(9.5, 8.8, 10.5));
  const targetLookAt = useRef(new THREE.Vector3(0, 0.5, 0));

  // A2A communication bursts: every NEW bus message between two agents
  // queues a packet that flies sender -> receiver in the scene (see the
  // render loop). Seen ids are seeded on first sight so an SSE replay
  // backlog never floods the scene with stale packets.
  const burstQueueRef = useRef<Array<{ from: AgentId; to: AgentId }>>([]);
  const seenBurstIdsRef = useRef<Set<string>>(new Set());
  const burstSeededRef = useRef(false);

  useEffect(() => {
    if (!messages) return;
    if (!burstSeededRef.current) {
      messages.forEach((m) => seenBurstIdsRef.current.add(m.id));
      burstSeededRef.current = true;
      return;
    }
    for (const m of messages) {
      if (seenBurstIdsRef.current.has(m.id)) continue;
      seenBurstIdsRef.current.add(m.id);
      const from = m.sender as AgentId;
      const to = m.receiver as AgentId;
      if (!(from in AGENT_POSITIONS) || !(to in AGENT_POSITIONS) || from === to) continue;
      burstQueueRef.current.push({ from, to });
      if (burstQueueRef.current.length > 24) burstQueueRef.current.shift();
    }
  }, [messages]);
  // True only while the camera should glide toward a newly chosen preset.
  // Cleared when the glide finishes OR when the user grabs the camera, so
  // the per-frame lerp never fights manual orbiting (the "camera jump" bug).
  const transitionRef = useRef(false);

  useEffect(() => {
    const preset = cameraPreset;
    if (preset === 'focus' && selectedAgentId) {
      const p = AGENT_POSITIONS[selectedAgentId];
      targetCamPos.current.set(p.x + 3.6, 3.8, p.z + 4.2);
      targetLookAt.current.set(p.x, 0.8, p.z);
      transitionRef.current = true;
    } else if (preset === 'focus' && !selectedAgentId) {
      // Focus with no selection: keep the current view (do nothing).
    } else if (preset === 'topdown') {
      targetCamPos.current.set(0.01, 14.5, 0.5);
      targetLookAt.current.set(0, 0, 0);
      transitionRef.current = true;
    } else if (preset === 'trace') {
      targetCamPos.current.set(-6.5, 6.2, 9.5);
      targetLookAt.current.set(0.5, 0.6, 0);
      transitionRef.current = true;
    } else {
      targetCamPos.current.set(9.5, 8.8, 10.5);
      targetLookAt.current.set(0, 0.5, 0);
      transitionRef.current = true;
    }
  }, [cameraPreset, selectedAgentId]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#090D16');
    scene.fog = new THREE.FogExp2('#090D16', 0.032);

    const camera = new THREE.PerspectiveCamera(
      40,
      container.clientWidth / container.clientHeight,
      0.1,
      100
    );
    camera.position.copy(targetCamPos.current);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    } catch {
      // No WebGL (old browser / blocked context): show a message instead of a blank box.
      setWebglFailed(true);
      return;
    }
    setWebglFailed(false);
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.maxPolarAngle = Math.PI / 2.15;
    controls.minDistance = 4;
    controls.maxDistance = 24;
    // User grabbed the camera: cancel any preset glide so the per-frame
    // lerp never fights manual orbiting (camera-jump fix).
    const handleControlsStart = () => {
      transitionRef.current = false;
    };
    controls.addEventListener('start', handleControlsStart);

    // Lights
    const ambient = new THREE.AmbientLight('#8BA3C7', 0.85);
    scene.add(ambient);

    const dirLight = new THREE.DirectionalLight('#E0F2FE', 1.4);
    dirLight.position.set(8, 14, 6);
    dirLight.castShadow = true;
    scene.add(dirLight);

    // Custom Canvas Texture for Glowing "+" Isometric Grid Floor
    const gridCanvas = document.createElement('canvas');
    gridCanvas.width = 256;
    gridCanvas.height = 256;
    const gCtx = gridCanvas.getContext('2d');
    if (gCtx) {
      gCtx.fillStyle = '#0B101D';
      gCtx.fillRect(0, 0, 256, 256);
      gCtx.strokeStyle = 'rgba(56, 189, 248, 0.14)';
      gCtx.lineWidth = 2;
      gCtx.strokeRect(0, 0, 256, 256);
      // Corner "+" cross
      gCtx.strokeStyle = 'rgba(139, 92, 246, 0.55)';
      gCtx.lineWidth = 3;
      gCtx.beginPath();
      gCtx.moveTo(120, 128);
      gCtx.lineTo(136, 128);
      gCtx.moveTo(128, 120);
      gCtx.lineTo(128, 136);
      gCtx.stroke();
    }

    const gridTex = new THREE.CanvasTexture(gridCanvas);
    gridTex.wrapS = THREE.RepeatWrapping;
    gridTex.wrapT = THREE.RepeatWrapping;
    gridTex.repeat.set(16, 16);

    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(36, 36),
      new THREE.MeshStandardMaterial({
        map: gridTex,
        roughness: 0.85,
        metalness: 0.15,
      })
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    // Build stylized low-poly agent bots & glowing pads
    const botMeshes: Record<AgentId, THREE.Group> = {} as Record<AgentId, THREE.Group>;
    const ringMeshes: Record<AgentId, THREE.Mesh> = {} as Record<AgentId, THREE.Mesh>;
    const clickableTargets: THREE.Object3D[] = [];

    const agentColors: Record<AgentId, string> = {
      data: '#00E5FF',
      ml: '#FF2A85',
      diagnosis: '#8B5CF6',
      critic: '#F59E0B',
      reporter: '#10B981',
    };

    (Object.keys(AGENT_POSITIONS) as AgentId[]).forEach((id) => {
      const pos = AGENT_POSITIONS[id];
      const color = new THREE.Color(agentColors[id]);
      const group = new THREE.Group();
      group.position.copy(pos);

      // Illuminated base pad
      const padRadius = id === 'diagnosis' ? 1.45 : 1.1;
      const pad = new THREE.Mesh(
        new THREE.CylinderGeometry(padRadius, padRadius * 1.12, 0.14, 32),
        new THREE.MeshStandardMaterial({
          color: '#131B2E',
          emissive: color,
          emissiveIntensity: 0.25,
          roughness: 0.4,
        })
      );
      pad.position.y = 0.07;
      pad.userData = { agentId: id };
      group.add(pad);
      clickableTargets.push(pad);

      // Glowing outer neon ring
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(padRadius * 0.96, padRadius * 1.08, 48),
        new THREE.MeshBasicMaterial({
          color,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.9,
        })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.15;
      group.add(ring);
      ringMeshes[id] = ring;

      // Stylized Cute Robot Body
      const botGroup = new THREE.Group();
      const torso = new THREE.Mesh(
        new THREE.CylinderGeometry(0.32, 0.38, 0.62, 16),
        new THREE.MeshStandardMaterial({ color: '#E2E8F0', roughness: 0.3, metalness: 0.4 })
      );
      torso.position.y = 0.55;
      torso.userData = { agentId: id };
      botGroup.add(torso);
      clickableTargets.push(torso);

      // Chest core
      const core = new THREE.Mesh(
        new THREE.SphereGeometry(0.12, 16, 16),
        new THREE.MeshBasicMaterial({ color })
      );
      core.position.set(0, 0.58, 0.33);
      botGroup.add(core);

      // Robot Head + Glowing Visor
      const head = new THREE.Mesh(
        new THREE.BoxGeometry(0.56, 0.4, 0.46),
        new THREE.MeshStandardMaterial({ color: '#F8FAFC', roughness: 0.25, metalness: 0.3 })
      );
      head.position.y = 1.12;
      head.userData = { agentId: id };
      botGroup.add(head);
      clickableTargets.push(head);

      const visor = new THREE.Mesh(
        new THREE.BoxGeometry(0.44, 0.2, 0.06),
        new THREE.MeshBasicMaterial({ color: '#090D16' })
      );
      visor.position.set(0, 1.12, 0.22);
      botGroup.add(visor);

      // Glowing eyes
      [-0.11, 0.11].forEach((ex) => {
        const eye = new THREE.Mesh(
          new THREE.SphereGeometry(0.045, 12, 12),
          new THREE.MeshBasicMaterial({ color })
        );
        eye.position.set(ex, 1.12, 0.25);
        botGroup.add(eye);
      });

      // Antenna
      const antenna = new THREE.Mesh(
        new THREE.SphereGeometry(0.065, 12, 12),
        new THREE.MeshBasicMaterial({ color })
      );
      antenna.position.set(0, 1.44, 0);
      botGroup.add(antenna);

      // Station Hologram Prop next to each bot
      if (id === 'data') {
        // Holographic waveform bars
        for (let i = -3; i <= 3; i++) {
          const bar = new THREE.Mesh(
            new THREE.BoxGeometry(0.08, 0.25 + Math.abs(Math.sin(i * 1.4)) * 0.55, 0.04),
            new THREE.MeshBasicMaterial({ color: '#00E5FF', transparent: true, opacity: 0.85 })
          );
          bar.position.set(-0.85 + i * 0.14, 0.9, -0.35);
          bar.rotation.y = Math.PI / 5;
          group.add(bar);
        }
      } else if (id === 'ml') {
        // Mini 3D Neural Lattice Nodes
        for (let layer = 0; layer < 2; layer++) {
          for (let n = 0; n < 3; n++) {
            const node = new THREE.Mesh(
              new THREE.SphereGeometry(0.08, 12, 12),
              new THREE.MeshBasicMaterial({ color: '#FF2A85' })
            );
            node.position.set(-0.95 + layer * 0.45, 0.65 + n * 0.32, -0.3);
            group.add(node);
          }
        }
      } else if (id === 'diagnosis') {
        // Orbiting Tree-of-Thought Nodes
        for (let b = 0; b < 4; b++) {
          const angle = (b * Math.PI) / 2 + 0.4;
          const totNode = new THREE.Mesh(
            new THREE.OctahedronGeometry(0.14),
            new THREE.MeshBasicMaterial({ color: '#A78BFA', wireframe: false })
          );
          totNode.position.set(Math.cos(angle) * 1.1, 1.45, Math.sin(angle) * 1.1);
          group.add(totNode);
        }
      } else if (id === 'critic') {
        // Floating Golden Policy Audit Card
        const tablet = new THREE.Mesh(
          new THREE.BoxGeometry(0.06, 0.72, 0.54),
          new THREE.MeshBasicMaterial({ color: '#F59E0B', transparent: true, opacity: 0.45 })
        );
        tablet.position.set(0.85, 1.0, -0.25);
        group.add(tablet);
      } else if (id === 'reporter') {
        // Floating Emerald Clinical Summary Hologram
        const reportHol = new THREE.Mesh(
          new THREE.BoxGeometry(0.55, 0.75, 0.05),
          new THREE.MeshBasicMaterial({ color: '#10B981', transparent: true, opacity: 0.45 })
        );
        reportHol.position.set(0.8, 0.95, 0.25);
        reportHol.rotation.y = -Math.PI / 5;
        group.add(reportHol);
      }

      group.add(botGroup);
      botMeshes[id] = botGroup;
      scene.add(group);
    });

    // Build Luminous Message-Bus Pathways & Traveling Data Packets
    interface Packet {
      mesh: THREE.Mesh;
      curve: THREE.QuadraticBezierCurve3;
      t: number;
      speedOffset: number;
    }
    const packets: Packet[] = [];
    // Route line materials keyed "from->to" so a real message can flash
    // its route (both directions share one visual line per ROUTES pair).
    const routeLines = new Map<string, THREE.LineBasicMaterial>();
    const routeKey = (a: AgentId, b: AgentId) => {
      const pair = ROUTES.find(
        ([f, t]) => (f === a && t === b) || (f === b && t === a)
      );
      return pair ? `${pair[0]}->${pair[1]}` : `${a}->${b}`;
    };

    ROUTES.forEach(([fromId, toId, hex], idx) => {
      const start = AGENT_POSITIONS[fromId].clone().setY(0.16);
      const end = AGENT_POSITIONS[toId].clone().setY(0.16);
      const mid = start.clone().lerp(end, 0.5);
      mid.y += 0.25 + (idx % 2) * 0.2;

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const points = curve.getPoints(36);
      const lineGeo = new THREE.BufferGeometry().setFromPoints(points);
      const lineMat = new THREE.LineBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.16,
      });
      routeLines.set(`${fromId}->${toId}`, lineMat);
      scene.add(new THREE.Line(lineGeo, lineMat));

      // Two faint ambient packets per path — background life only; real
      // messages get the bright burst packets below.
      for (let p = 0; p < 2; p++) {
        const packetMesh = new THREE.Mesh(
          new THREE.SphereGeometry(0.055, 10, 10),
          new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.5 })
        );
        scene.add(packetMesh);
        packets.push({
          mesh: packetMesh,
          curve,
          t: p * 0.5 + idx * 0.13,
          speedOffset: 0.14 + (idx % 3) * 0.03,
        });
      }
    });

    // Event-driven A2A bursts: bright packet + trail flying the arc from
    // sender to receiver, a route flash, and an arrival ripple + receiver
    // pop when it lands.
    let sceneElapsed = 0;
    interface Burst {
      group: THREE.Group;
      halo: THREE.Mesh;
      trail: THREE.Line;
      trailGeo: THREE.BufferGeometry;
      curve: THREE.QuadraticBezierCurve3;
      t: number;
      from: AgentId;
      to: AgentId;
      arrived: boolean;
    }
    interface Ripple {
      mesh: THREE.Mesh;
      age: number;
    }
    const bursts: Burst[] = [];
    const ripples: Ripple[] = [];
    const pulseUntil = new Map<AgentId, number>();
    const flashUntil = new Map<string, number>();

    const spawnBurst = (from: AgentId, to: AgentId) => {
      const color = new THREE.Color(SENDER_COLORS[from]);
      const start = AGENT_POSITIONS[from].clone().setY(1.0);
      const end = AGENT_POSITIONS[to].clone().setY(1.0);
      const mid = start.clone().lerp(end, 0.5);
      mid.y += 0.85;
      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);

      const group = new THREE.Group();
      const core = new THREE.Mesh(
        new THREE.SphereGeometry(0.085, 14, 14),
        new THREE.MeshBasicMaterial({ color: '#FFFFFF' })
      );
      group.add(core);
      const halo = new THREE.Mesh(
        new THREE.SphereGeometry(0.17, 14, 14),
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.38,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      group.add(halo);
      group.position.copy(start);
      scene.add(group);

      const trailGeo = new THREE.BufferGeometry().setFromPoints(curve.getPoints(40));
      trailGeo.setDrawRange(0, 0);
      const trail = new THREE.Line(
        trailGeo,
        new THREE.LineBasicMaterial({
          color,
          transparent: true,
          opacity: 0.85,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      );
      scene.add(trail);
      bursts.push({ group, halo, trail, trailGeo, curve, t: 0, from, to, arrived: false });
      flashUntil.set(routeKey(from, to), sceneElapsed + 0.9);
    };

    const disposeBurst = (burst: Burst) => {
      scene.remove(burst.group);
      scene.remove(burst.trail);
      burst.group.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        mesh.geometry?.dispose();
        (mesh.material as THREE.Material)?.dispose();
      });
      burst.trailGeo.dispose();
      (burst.trail.material as THREE.Material).dispose();
    };

    // Raycaster for clicking 3D robots — select only on a real click
    // (pointerup within a few px of pointerdown), never on drag/orbit.
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const handlePointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };
    const handlePointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return; // drag, not a click
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(clickableTargets, false);
      const hit = hits.length > 0 ? hits[0] : undefined;
      if (hit && hit.object.userData.agentId) {
        onSelectRef.current(hit.object.userData.agentId as AgentId);
      }
    };
    renderer.domElement.addEventListener('pointerdown', handlePointerDown);
    renderer.domElement.addEventListener('pointerup', handlePointerUp);

    // Resize listener
    const handleResize = () => {
      if (!container) return;
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener('resize', handleResize);

    // Main Render Loop
    const clock = new THREE.Clock();
    let frameId = 0;
    let frames = 0;
    let fpsTimer = 0;

    const animate = () => {
      frameId = requestAnimationFrame(animate);
      const delta = clock.getDelta();
      const elapsed = clock.getElapsedTime();
      const { isPlaying: playing, speed: spd, activeAgentId: activeId, selectedAgentId: selId, onFps: fpsCb } = stateRef.current;

      // Real FPS reporting (updated once per second)
      frames += 1;
      fpsTimer += delta;
      if (fpsTimer >= 1 && fpsCb) {
        fpsCb(Math.round(frames / fpsTimer));
        frames = 0;
        fpsTimer = 0;
      }

      // Smooth camera preset interpolation — only while a glide is active
      // (preset change). Stops when the target is reached or the user grabs
      // the camera, so manual orbiting is never fought (camera-jump fix).
      if (transitionRef.current) {
        camera.position.lerp(targetCamPos.current, 0.05);
        controls.target.lerp(targetLookAt.current, 0.06);
        if (
          camera.position.distanceTo(targetCamPos.current) < 0.06 &&
          controls.target.distanceTo(targetLookAt.current) < 0.06
        ) {
          camera.position.copy(targetCamPos.current);
          controls.target.copy(targetLookAt.current);
          transitionRef.current = false;
        }
      }
      controls.update();

      // Animate agent bots & rings
      (Object.keys(botMeshes) as AgentId[]).forEach((id, i) => {
        const bot = botMeshes[id];
        const ring = ringMeshes[id];
        const isHighlighted = id === activeId || id === selId;
        const bobSpeed = playing ? 2.4 * spd : 1.1;
        bot.position.y = Math.sin(elapsed * bobSpeed + i) * (isHighlighted ? 0.14 : 0.05);
        bot.rotation.y = Math.sin(elapsed * 0.7 + i * 1.2) * 0.25;

        const scalePulse = isHighlighted ? 1.12 + Math.sin(elapsed * 6) * 0.06 : 1.0;
        ring.scale.set(scalePulse, scalePulse, 1);
        // Arrival pop: a delivered message briefly enlarges the receiver.
        const pulseLeft = (pulseUntil.get(id) ?? 0) - elapsed;
        const pop = pulseLeft > 0 ? 1 + 0.16 * Math.sin((1 - pulseLeft / 0.55) * Math.PI) : 1;
        bot.scale.setScalar(Math.max(1, pop));

        // Project 3D position to 2D floating HTML badge
        const badgeEl = labelRefs.current[id];
        if (badgeEl && container) {
          const anchor = AGENT_POSITIONS[id].clone().add(new THREE.Vector3(0, 1.85, 0));
          anchor.project(camera);
          const x = (anchor.x * 0.5 + 0.5) * container.clientWidth;
          const y = (-anchor.y * 0.5 + 0.5) * container.clientHeight;
          badgeEl.style.transform = `translate(-50%, -50%) translate(${x}px, ${y}px)`;
          badgeEl.style.opacity = anchor.z < 1 ? '1' : '0';
        }
      });

      // Animate traveling light packets along message bus
      packets.forEach((pkt) => {
        if (playing) {
          pkt.t = (pkt.t + delta * pkt.speedOffset * spd) % 1;
        }
        const pos = pkt.curve.getPoint(pkt.t);
        pkt.mesh.position.copy(pos);
      });

      // A2A bursts: spawn from the message queue, fly the arc, land with a
      // ripple + receiver pop, then clean up.
      sceneElapsed = elapsed;
      let spawned = 0;
      while (burstQueueRef.current.length > 0 && bursts.length < 14 && spawned < 3) {
        const next = burstQueueRef.current.shift()!;
        spawnBurst(next.from, next.to);
        spawned += 1;
      }
      for (let i = bursts.length - 1; i >= 0; i--) {
        const burst = bursts[i]!;
        if (playing) burst.t = Math.min(1, burst.t + delta * 0.85 * spd);
        burst.group.position.copy(burst.curve.getPoint(burst.t));
        burst.halo.scale.setScalar(1 + Math.sin(elapsed * 16) * 0.22);
        burst.trailGeo.setDrawRange(0, Math.max(2, Math.floor(burst.t * 40) + 1));
        if (burst.t >= 1 && !burst.arrived) {
          burst.arrived = true;
          pulseUntil.set(burst.to, elapsed + 0.55);
          const rippleMesh = new THREE.Mesh(
            new THREE.RingGeometry(0.2, 0.27, 40),
            new THREE.MeshBasicMaterial({
              color: SENDER_COLORS[burst.from],
              transparent: true,
              opacity: 0.85,
              side: THREE.DoubleSide,
              depthWrite: false,
            })
          );
          rippleMesh.rotation.x = -Math.PI / 2;
          const endPos = AGENT_POSITIONS[burst.to];
          rippleMesh.position.set(endPos.x, 0.18, endPos.z);
          scene.add(rippleMesh);
          ripples.push({ mesh: rippleMesh, age: 0 });
          disposeBurst(burst);
          bursts.splice(i, 1);
          continue;
        }
      }
      for (let i = ripples.length - 1; i >= 0; i--) {
        const ripple = ripples[i]!;
        ripple.age += delta;
        const s = 1 + ripple.age * 3.4;
        ripple.mesh.scale.set(s, s, 1);
        const mat = ripple.mesh.material as THREE.MeshBasicMaterial;
        mat.opacity = Math.max(0, 0.85 - ripple.age * 1.7);
        if (ripple.age > 0.55) {
          scene.remove(ripple.mesh);
          ripple.mesh.geometry.dispose();
          mat.dispose();
          ripples.splice(i, 1);
        }
      }
      routeLines.forEach((mat, key) => {
        const flashing = (flashUntil.get(key) ?? 0) > elapsed;
        const target = flashing ? 0.8 : 0.16;
        mat.opacity += (target - mat.opacity) * 0.18;
      });

      renderer.render(scene, camera);
    };

    animate();

    return () => {
      cancelAnimationFrame(frameId);
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown);
      renderer.domElement.removeEventListener('pointerup', handlePointerUp);
      controls.removeEventListener('start', handleControlsStart);
      controls.dispose();
      renderer.dispose();
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
    };
    // Scene built once; prop changes flow through stateRef/onSelectRef.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="relative flex-1 w-full h-full overflow-hidden rounded-xl border border-slate-200 shadow-sm bg-[#090D16]">
      {/* WebGL Canvas Container */}
      <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

      {/* WebGL unavailable fallback — never a blank box */}
      {webglFailed && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center p-6 bg-[#090D16] z-10">
          <div className="text-sm font-bold tracking-wide text-white">3D view unavailable</div>
          <p className="text-xs text-slate-400 max-w-sm">
            WebGL could not start in this browser. Everything else (cases, run,
            reasoning logs, memory, ask &amp; evaluation) still works — use the
            tabs above.
          </p>
        </div>
      )}

      {/* 2D Projected Floating Agent Labels */}
      {agents.map((agent) => {
        const isSelected = selectedAgentId === agent.id || activeAgentId === agent.id;
        return (
          <div
            key={agent.id}
            ref={(el) => {
              labelRefs.current[agent.id] = el;
            }}
            onClick={() => onSelectAgent(agent.id)}
            style={{ borderColor: agent.colorHex }}
            className={`pointer-events-auto cursor-pointer select-none absolute top-0 left-0 px-2.5 py-1 rounded-lg border shadow-sm backdrop-blur-md transition ${
              isSelected
                ? 'bg-white scale-105'
                : 'bg-white/90 opacity-90 hover:opacity-100'
            }`}
          >
            <div className="text-[11px] font-semibold text-slate-800 leading-tight">
              {agent.title.charAt(0) + agent.title.slice(1).toLowerCase()}
            </div>
            <div
              className="text-[10px] leading-tight"
              style={{ color: agent.colorHex }}
            >
              {agent.status === 'READY'
                ? 'Ready'
                : agent.status === 'ACTIVE'
                  ? 'Working'
                  : 'Waiting'}
            </div>
          </div>
        );
      })}

      {/* Interactive "Click to Run Simulation" Prompt Overlay */}
      {!hasStarted && (
        <div
          onClick={onStartSimulation}
          className="absolute bottom-20 left-1/2 -translate-x-1/2 flex flex-col items-center cursor-pointer group z-20"
        >
          <svg
            className="w-8 h-8 text-teal-700 mb-1 animate-bounce"
            viewBox="0 0 36 36"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
          >
            <path d="M18 30 C16 20, 20 14, 24 6 M24 6 L17 9 M24 6 L27 13" strokeLinecap="round" />
          </svg>
          <div className="px-4 py-2.5 rounded-lg bg-white/95 border border-slate-200 shadow-md group-hover:border-teal-600 transition text-center">
            <div className="flex items-center gap-2 text-[13px] font-semibold text-slate-800">
              <Play className="w-3.5 h-3.5 text-teal-700 fill-teal-700" />
              Click to run the simulation
            </div>
            <div className="text-[11px] text-teal-700 mt-0.5">
              The team is ready when you are
            </div>
          </div>
        </div>
      )}

      {/* Bottom Simulation Controls & Camera Presets Bar */}
      <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg bg-white/95 border border-slate-200 shadow-sm backdrop-blur-md z-20">
        {/* Playback & Speed */}
        <div className="flex items-center gap-2">
          <button
            onClick={onTogglePlay}
            className="p-1.5 rounded-lg bg-teal-700 hover:bg-teal-800 text-white transition"
            title={isPlaying ? 'Pause' : 'Play'}
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={onStartSimulation}
            className="p-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-600 transition"
            title="Restart Episode"
          >
            <FastForward className="w-3.5 h-3.5" />
          </button>

          <div className="flex items-center gap-1 ml-1 bg-slate-100 px-1 py-0.5 rounded-lg border border-slate-200">
            {[1, 2, 4].map((s) => (
              <button
                key={s}
                onClick={() => onChangeSpeed(s)}
                className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition ${
                  speed === s
                    ? 'bg-teal-700 text-white'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                {s}x
              </button>
            ))}
          </div>
        </div>

        {/* Camera View Modes */}
        <div className="flex items-center gap-1.5">
          {(
            [
              { id: 'isometric', label: 'Isometric' },
              { id: 'topdown', label: 'Top view' },
              { id: 'focus', label: 'Focus agent' },
              { id: 'trace', label: 'Trace view' },
            ] as { id: CameraPreset; label: string }[]
          ).map((mode) => (
            <button
              key={mode.id}
              onClick={() => onChangePreset(mode.id)}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition border ${
                cameraPreset === mode.id
                  ? 'bg-teal-700 text-white border-teal-700'
                  : 'bg-white text-slate-600 border-slate-300 hover:border-slate-400'
              }`}
            >
              {mode.label}
            </button>
          ))}
        </div>

        {/* Utility Icons */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={onToggleMute}
            className="p-1.5 rounded-lg bg-white border border-slate-300 text-slate-500 hover:text-teal-700 transition"
            title="Toggle Audio Feedback"
          >
            {isMuted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={() => {
              onSelectAgent(null);
              onChangePreset('isometric');
            }}
            className="p-1.5 rounded-lg bg-white border border-slate-300 text-slate-500 hover:text-teal-700 transition"
            title="Reset Camera"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => onChangePreset('topdown')}
            className="p-1.5 rounded-lg bg-white border border-slate-300 text-slate-500 hover:text-teal-700 transition"
            title="Compass / Top View"
          >
            <Compass className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => onChangePreset('isometric')}
            className="p-1.5 rounded-lg bg-white border border-slate-300 text-slate-500 hover:text-teal-700 transition"
            title="Fit Workspace"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
};
