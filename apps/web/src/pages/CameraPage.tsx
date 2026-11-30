import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import type { ZoneId } from '@bk/shared';
import {
  VisionPipeline,
  ZonePresenceTracker,
  normalizeRect,
  type Point2D,
  type PresencePhase,
  type Rect,
} from '@bk/vision';
import { useSessionSocket } from '../hooks/useSessionSocket';
import {
  analyzeZoneCrop,
  buildCropPacket,
  clearVisionZone,
  fetchVisionStatus,
  injectDebugCard,
  type VisionZoneKey,
} from '../vision/visionApi';

type ZoneKey = VisionZoneKey;

const ZONE_ORDER: ZoneKey[] = ['DEALER', 'PLAYER_1', 'PLAYER_2', 'PLAYER_3'];
const ZONE_LABEL: Record<ZoneKey, string> = {
  DEALER: 'BANQUE',
  PLAYER_1: 'P1',
  PLAYER_2: 'P2',
  PLAYER_3: 'P3',
};
const ZONE_COLOR: Record<ZoneKey, string> = {
  DEALER: '#d4b56a',
  PLAYER_1: '#3d9b6e',
  PLAYER_2: '#3a7bd5',
  PLAYER_3: '#c45c5c',
};

/** Wait after PRESENT confirm before one Gemini ID call */
const STABILIZE_MS = 150;

interface StoredZones {
  zones: Partial<Record<ZoneKey, Rect>>;
  imageSize: { width: number; height: number };
}

interface ZoneUi {
  phase: PresencePhase | 'EMPTY';
  local: string;
  cards: string;
  status: string;
  conf: number;
}

interface TimingUi {
  localMs: number;
  cropMs: number;
  geminiMs: number;
  parseMs: number;
  totalMs: number;
}

function storageKey(sessionId: string) {
  return `bk_zones_v3_${sessionId.toUpperCase()}`;
}

function phaseLabel(p: PresencePhase | 'EMPTY'): string {
  if (p === 'ABSENT' || p === 'EMPTY') return 'EMPTY';
  if (p === 'CANDIDATE') return 'CARD_CANDIDATE';
  if (p === 'PRESENT') return 'CARD_PRESENT';
  if (p === 'REMOVING') return 'CARD_REMOVED';
  return String(p);
}

export function CameraPage() {
  const { sessionId = '' } = useParams();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const pipelineRef = useRef<VisionPipeline | null>(null);
  const presenceRef = useRef(
    new ZonePresenceTracker({
      enterScore: 8,
      exitScore: 5,
      confirmFrames: 3,
      clearFrames: 4,
    }),
  );
  const zonesRef = useRef<Partial<Record<ZoneKey, Rect>>>({});
  const lockedRef = useRef(false);
  /** One Gemini ID request per PRESENT cycle */
  const idRequested = useRef<Partial<Record<ZoneKey, boolean>>>({});
  const prevPhase = useRef<Partial<Record<ZoneKey, PresencePhase>>>({});
  const debounceTimer = useRef<Partial<Record<ZoneKey, number>>>({});
  const abortRef = useRef<Partial<Record<ZoneKey, AbortController>>>({});
  const inFlight = useRef<Partial<Record<ZoneKey, number>>>({});
  /** Global: at most one Gemini HTTP in flight */
  const globalInFlight = useRef(false);
  const quotaRef = useRef(false);
  const liveIdRef = useRef(false);
  const rafRef = useRef(0);
  const lastTapAt = useRef(0);
  const logRef = useRef<string[]>([]);
  const localApiCalls = useRef(0);

  const [running, setRunning] = useState(false);
  const [locked, setLocked] = useState(false);
  /** DEBUG: no automatic Gemini — only TEST buttons */
  const [liveId, setLiveId] = useState(false);
  const [diag, setDiag] = useState('Démarre la caméra');
  const [stepIndex, setStepIndex] = useState(0);
  const [tapPhase, setTapPhase] = useState<'TL' | 'BR'>('TL');
  const [firstTap, setFirstTap] = useState<Point2D | null>(null);
  const [zones, setZones] = useState<Partial<Record<ZoneKey, Rect>>>({});
  const [previewCorner, setPreviewCorner] = useState<Point2D | null>(null);
  const [zoneUi, setZoneUi] = useState<Partial<Record<ZoneKey, ZoneUi>>>({});
  const [providerInfo, setProviderInfo] = useState({
    ready: false,
    online: false,
    vision: 'OFFLINE' as 'ONLINE' | 'OFFLINE' | 'QUOTA',
    provider: '…',
    model: '…',
    modelStatus: 'UNKNOWN' as 'AVAILABLE' | 'ERROR' | 'QUOTA' | 'UNKNOWN',
    hasKey: false,
    circuitRemainingMs: 0,
  });
  const [parsedLine, setParsedLine] = useState('');
  const [sentPreview, setSentPreview] = useState<{
    zone: ZoneKey;
    dataUrl: string;
    width: number;
    height: number;
    bytes: number;
  } | null>(null);
  const [rawResponse, setRawResponse] = useState('');
  const [timing, setTiming] = useState<TimingUi>({
    localMs: 0,
    cropMs: 0,
    geminiMs: 0,
    parseMs: 0,
    totalMs: 0,
  });
  const [apiCalls, setApiCalls] = useState(0);
  const [httpStatus, setHttpStatus] = useState<number | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [frameOk, setFrameOk] = useState(false);
  const [fps, setFps] = useState(0);
  const [analyzing, setAnalyzing] = useState<ZoneKey | null>(null);
  const [lastEvent, setLastEvent] = useState('NONE');

  const { connected, emitCalibration, emitMetrics } = useSessionSocket(
    sessionId.toUpperCase(),
    'CAMERA',
  );

  const currentZone = ZONE_ORDER[stepIndex] as ZoneKey | undefined;
  const allZonesReady = ZONE_ORDER.every((z) => zones[z]);

  const pushLog = useCallback((line: string) => {
    const stamp = new Date().toISOString().slice(11, 19);
    logRef.current = [`${stamp} ${line}`, ...logRef.current].slice(0, 24);
  }, []);

  useEffect(() => {
    lockedRef.current = locked;
  }, [locked]);
  useEffect(() => {
    zonesRef.current = zones;
  }, [zones]);
  useEffect(() => {
    liveIdRef.current = liveId;
  }, [liveId]);
  useEffect(() => {
    quotaRef.current = providerInfo.vision === 'QUOTA' || providerInfo.modelStatus === 'QUOTA';
  }, [providerInfo.vision, providerInfo.modelStatus]);

  useEffect(() => {
    pipelineRef.current = new VisionPipeline();
    void fetchVisionStatus()
      .then((s) => {
        const quota = Boolean(s.quotaExceeded || s.vision === 'QUOTA' || s.modelStatus === 'QUOTA');
        const online = !quota && Boolean(s.online ?? s.ready);
        setProviderInfo({
          ready: s.ready,
          online,
          vision: quota ? 'QUOTA' : s.vision === 'ONLINE' || online ? 'ONLINE' : 'OFFLINE',
          provider: s.provider,
          model: s.model,
          modelStatus: s.modelStatus ?? (online ? 'AVAILABLE' : 'ERROR'),
          hasKey: s.hasGeminiKey || s.hasOpenAIKey,
          circuitRemainingMs: s.circuitRemainingMs ?? 0,
        });
        quotaRef.current = quota;
        pushLog(
          `GEMINI MODEL=${s.model} STATUS=${s.modelStatus ?? '?'} VISION=${quota ? 'QUOTA' : s.vision ?? '?'}`,
        );
        if (quota) {
          setLiveId(false);
          liveIdRef.current = false;
          setDiag('GEMINI QUOTA EXCEEDED — présence locale OK, ID bloqué');
        }
      })
      .catch((e) => pushLog(`status err ${e}`));

    try {
      const raw = localStorage.getItem(storageKey(sessionId));
      if (raw) {
        const stored = JSON.parse(raw) as StoredZones;
        if (stored?.zones && ZONE_ORDER.every((z) => stored.zones[z])) {
          setZones(stored.zones);
          setStepIndex(ZONE_ORDER.length);
          setDiag('Zones OK — caméra puis VERROUILLER (table vide)');
        }
      }
    } catch {
      /* ignore */
    }
  }, [sessionId, pushLog]);

  const stepHelp = useMemo(() => {
    if (providerInfo.vision === 'QUOTA') {
      return 'QUOTA GEMINI — présence locale active, pas d’ID auto';
    }
    if (locked) {
      return liveId
        ? 'Présence locale → 1 appel Gemini / pose. Caméra non bloquée.'
        : 'Présence locale ON · Live ID OFF — utilise TEST GEMINI (P1)';
    }
    if (!currentZone) return 'Table VIDE → VERROUILLER';
    return tapPhase === 'TL'
      ? `${ZONE_LABEL[currentZone]} : HAUT-GAUCHE`
      : `${ZONE_LABEL[currentZone]} : BAS-DROIT`;
  }, [locked, currentZone, tapPhase, liveId, providerInfo.vision]);

  const markQuota = useCallback(
    (msg: string) => {
      quotaRef.current = true;
      setLiveId(false);
      liveIdRef.current = false;
      setProviderInfo((p) => ({
        ...p,
        online: false,
        vision: 'QUOTA',
        modelStatus: 'QUOTA',
        ready: false,
      }));
      setLastEvent('GEMINI_QUOTA_EXCEEDED');
      setDiag('GEMINI QUOTA EXCEEDED — circuit ouvert, 0 nouvel appel');
      pushLog(`QUOTA ${msg.slice(0, 120)}`);
    },
    [pushLog],
  );

  const startCamera = useCallback(async () => {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 60 },
      },
      audio: false,
    });
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      const v = videoRef.current;
      const apply = () => {
        if (v.parentElement && v.videoWidth) {
          v.parentElement.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`;
        }
      };
      if (v.videoWidth) apply();
      else v.onloadedmetadata = apply;
    }
    setRunning(true);
    setDiag(allZonesReady ? 'Table VIDE → VERROUILLER' : 'Définis les 4 zones');
  }, [allZonesReady]);

  const lockZones = useCallback(() => {
    const pipe = pipelineRef.current;
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!pipe || !canvas || !ZONE_ORDER.every((z) => zones[z])) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (ctx && video?.videoWidth) ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const empty =
      ctx && canvas.width
        ? ctx.getImageData(0, 0, canvas.width, canvas.height)
        : null;
    const payload: Partial<Record<ZoneId, Rect>> = {
      DEALER: zones.DEALER,
      PLAYER_1: zones.PLAYER_1,
      PLAYER_2: zones.PLAYER_2,
      PLAYER_3: zones.PLAYER_3,
    };
    pipe.calibrateFromImageZones(
      payload,
      { width: canvas.width, height: canvas.height },
      empty,
    );
    if (empty) {
      presenceRef.current.captureBaselines(
        empty,
        ZONE_ORDER.map((z) => ({ zone: z as ZoneId, rect: zones[z]! })),
      );
    }
    idRequested.current = {};
    prevPhase.current = {};
    setZoneUi({});
    setLocked(true);
    setLastEvent('ZONES_LOCKED');
    setDiag(
      liveIdRef.current
        ? 'Lock OK — pose une carte (1 Gemini / présence)'
        : 'Lock OK — présence locale · Live ID OFF',
    );
    pushLog('ZONES LOCK · presence baseline');
    emitCalibration({
      zones: payload,
      imageSize: { width: canvas.width, height: canvas.height },
      manualImageZones: true,
      homography: pipe.getCalibration()?.homography ?? [],
    });
    try {
      localStorage.setItem(
        storageKey(sessionId),
        JSON.stringify({
          zones,
          imageSize: { width: canvas.width, height: canvas.height },
        } satisfies StoredZones),
      );
    } catch {
      /* ignore */
    }
  }, [zones, emitCalibration, sessionId, pushLog]);

  const runGemini = useCallback(
    async (zone: ZoneKey, reason: string, manual: boolean) => {
      const canvas = canvasRef.current;
      const rect = zonesRef.current[zone];
      if (!canvas || !rect) return;

      if (quotaRef.current && !manual) {
        pushLog(`${zone} SKIP quota (${reason})`);
        return;
      }
      if (quotaRef.current && manual) {
        setDiag('GEMINI QUOTA EXCEEDED — attends le reset ou change de clé');
        setLastEvent('GEMINI_QUOTA_EXCEEDED');
        pushLog('TEST blocked — quota circuit open');
        return;
      }
      if (globalInFlight.current && !manual) {
        pushLog(`${zone} SKIP busy (${reason})`);
        return;
      }

      abortRef.current[zone]?.abort();
      const ac = new AbortController();
      abortRef.current[zone] = ac;
      const seq = (inFlight.current[zone] ?? 0) + 1;
      inFlight.current[zone] = seq;
      globalInFlight.current = true;

      const tLocal = performance.now();
      const packet = buildCropPacket(canvas, rect);
      setSentPreview({
        zone,
        dataUrl: packet.dataUrl,
        width: packet.width,
        height: packet.height,
        bytes: packet.bytes,
      });
      setAnalyzing(zone);
      setParsedLine('');
      setLastEvent(`ANALYSING ${ZONE_LABEL[zone]}`);
      localApiCalls.current += 1;
      setApiCalls(localApiCalls.current);
      pushLog(
        `${zone} SEND ${packet.width}x${packet.height} ${packet.bytes}B (${reason})`,
      );

      const t0 = performance.now();
      try {
        const out = await analyzeZoneCrop(
          sessionId.toUpperCase(),
          zone,
          packet.base64,
          'image/jpeg',
          ac.signal,
        );
        if (inFlight.current[zone] !== seq) return;

        if (out.skipped) {
          pushLog(`${zone} SKIPPED ${out.reason}`);
          setDiag(`Skip: ${out.reason}`);
          return;
        }

        const geminiMs = out.result.latencyMs || Math.round(performance.now() - t0);
        const rawObj = out.result.raw as {
          text?: string;
          httpStatus?: number;
          httpMs?: number;
          model?: string;
        } | undefined;
        setRawResponse(
          typeof rawObj?.text === 'string'
            ? rawObj.text
            : JSON.stringify(out.result.raw ?? out.result, null, 2),
        );
        setHttpStatus(rawObj?.httpStatus ?? 200);
        if (typeof out.state.apiCalls === 'number') {
          localApiCalls.current = Math.max(localApiCalls.current, out.state.apiCalls);
          setApiCalls(localApiCalls.current);
        }
        const totalMs = Math.round(packet.cropMs + (rawObj?.httpMs ?? geminiMs));
        setTiming({
          localMs: Math.round((performance.now() - tLocal - packet.cropMs) * 10) / 10,
          cropMs: packet.cropMs,
          geminiMs: rawObj?.httpMs ?? geminiMs,
          parseMs: 1,
          totalMs,
        });
        setProviderInfo((p) => ({
          ...p,
          provider: out.state.provider,
          model: out.result.model || out.state.model,
          ready: true,
          online: true,
          vision: 'ONLINE',
          modelStatus: 'AVAILABLE',
        }));

        const cards = out.result.cards.map((c) => c.code).join(' ') || 'EMPTY';
        const confPct = Math.round((out.result.confidence || 0) * 100);
        const pretty =
          out.result.cards.length === 0
            ? `${ZONE_LABEL[zone]} → [] (${out.result.status})`
            : `${ZONE_LABEL[zone]} → ${out.result.cards
                .map(
                  (c) =>
                    `${c.code} (${Math.round((c.confidence || out.result.confidence) * 100)}%)`,
                )
                .join(' ')}`;
        setParsedLine(pretty);
        setLastEvent(
          out.result.cards.length
            ? `CARD_ID ${ZONE_LABEL[zone]}=${cards}`
            : `EMPTY_ID ${ZONE_LABEL[zone]}`,
        );

        setZoneUi((prev) => ({
          ...prev,
          [zone]: {
            phase: prev[zone]?.phase || 'PRESENT',
            local: 'CARD_PRESENT',
            cards: out.result.cards.length ? cards : '[]',
            status: out.result.status,
            conf: out.result.confidence,
          },
        }));

        idRequested.current[zone] = true;

        pushLog(
          `${zone} ← ${out.result.status} [${out.result.cards.map((c) => c.code).join(',')}] ${geminiMs}ms`,
        );
        const injects = out.injectResults ?? [];
        for (const inj of injects) {
          for (const line of inj.pipeline ?? []) pushLog(line);
          pushLog(
            inj.ok
              ? `[inject] OK → croupier`
              : `[inject] FAIL ${inj.reason ?? '?'}`,
          );
        }
        if (injects.length && injects.every((i) => i.ok)) {
          setDiag(
            `${ZONE_LABEL[zone]} → ${cards} injecté CROUPIER · ${(totalMs / 1000).toFixed(3)}s`,
          );
        } else if (injects.length) {
          setDiag(
            `${ZONE_LABEL[zone]} → ${cards} mais moteur a rejeté: ${injects.map((i) => i.reason).join('; ')}`,
          );
        } else if (out.result.cards.length) {
          setDiag(
            `${ZONE_LABEL[zone]} → ${cards} — pas d’événement CARD_ADDED (tracker)`,
          );
        } else {
          setDiag(
            `${ZONE_LABEL[zone]} → ${cards}${confPct ? ` ${confPct}%` : ''} · TOTAL ${(totalMs / 1000).toFixed(3)}s`,
          );
        }
      } catch (e) {
        if ((e as Error).name === 'AbortError') return;
        const err = e as Error & { httpStatus?: number; body?: unknown };
        const msg = String(err.message);
        const mHttp = /HTTP (\d+)/.exec(msg);
        const code = mHttp ? Number(mHttp[1]) : err.httpStatus ?? null;
        setHttpStatus(code);
        setRawResponse(msg);
        setParsedLine('');

        if (code === 429 || /QUOTA_EXCEEDED|quota/i.test(msg)) {
          markQuota(msg);
          setZoneUi((prev) => ({
            ...prev,
            [zone]: {
              phase: prev[zone]?.phase || 'PRESENT',
              local: 'CARD_PRESENT',
              cards: 'UNKNOWN',
              status: 'quota',
              conf: 0,
            },
          }));
          idRequested.current[zone] = true; // do not retry this cycle
        } else if (/VISION OFFLINE|HTTP 404/.test(msg)) {
          setProviderInfo((p) => ({
            ...p,
            online: false,
            vision: 'OFFLINE',
            modelStatus: 'ERROR',
            ready: false,
          }));
        }
        pushLog(`${zone} ERROR ${msg.slice(0, 160)}`);
        setDiag(`Erreur Gemini: ${msg.slice(0, 120)}`);
      } finally {
        globalInFlight.current = false;
        if (inFlight.current[zone] === seq) setAnalyzing(null);
        setLogs([...logRef.current]);
      }
    },
    [sessionId, pushLog, markQuota],
  );

  const scheduleIdentify = useCallback(
    (_zone: ZoneKey, reason: string) => {
      // VISION_MODE=DEBUG — never auto-call Gemini
      pushLog(`PRESENT ${reason} — no auto Gemini (DEBUG). Use TEST buttons.`);
    },
    [pushLog],
  );

  const testCardToCroupier = useCallback(async () => {
    pushLog('[TEST] CARD → CROUPIER (no Gemini)');
    setLastEvent('TEST CARD → BACKEND');
    try {
      const out = await injectDebugCard(sessionId.toUpperCase(), 'PLAYER_1', 'AH');
      for (const line of out.pipeline ?? []) pushLog(line);
      if (out.ok) {
        setDiag('TEST CARD OK — regarde le site CROUPIER : P1 = A♥');
        setLastEvent('TEST CARD OK → WEBSOCKET');
        setParsedLine('P1 → AH (inject TEST)');
      } else {
        setDiag(`TEST CARD ÉCHEC: ${out.reason || out.error}`);
        setLastEvent(`TEST FAIL: ${out.reason || out.error}`);
        setRawResponse(JSON.stringify(out, null, 2));
      }
    } catch (e) {
      setDiag(`TEST CARD erreur réseau: ${e}`);
      pushLog(`TEST err ${e}`);
    }
    setLogs([...logRef.current]);
  }, [sessionId, pushLog]);

  const onLocalClear = useCallback(
    async (zone: ZoneKey) => {
      idRequested.current[zone] = false;
      const prevTimer = debounceTimer.current[zone];
      if (prevTimer) window.clearTimeout(prevTimer);
      abortRef.current[zone]?.abort();

      setZoneUi((prev) => ({
        ...prev,
        [zone]: {
          phase: 'ABSENT',
          local: 'EMPTY',
          cards: 'EMPTY',
          status: 'empty',
          conf: 1,
        },
      }));
      setLastEvent(`CARD_REMOVED ${ZONE_LABEL[zone]} (local)`);
      pushLog(`${zone} LOCAL CLEAR — 0 Gemini`);

      try {
        await clearVisionZone(sessionId.toUpperCase(), zone);
      } catch (e) {
        pushLog(`${zone} clear-zone err ${e}`);
      }
    },
    [sessionId, pushLog],
  );

  const testGemini = useCallback(() => {
    const z: ZoneKey = 'PLAYER_1';
    if (!zonesRef.current[z] || !lockedRef.current) {
      setDiag('Verrouille les zones d’abord');
      return;
    }
    // Manual single-shot — does not enable live loop
    void runGemini(z, 'TEST GEMINI', true);
  }, [runGemini]);

  // Camera loop — never awaits Gemini
  useEffect(() => {
    if (!running) return;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const overlay = overlayRef.current!;
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    const octx = overlay.getContext('2d')!;
    let frames = 0;
    let fpsTs = performance.now();
    let lastUi = 0;

    const loop = () => {
      rafRef.current = requestAnimationFrame(loop);
      if (video.readyState < 2 || !video.videoWidth) return;

      let w = canvas.width;
      let h = canvas.height;
      if (!lockedRef.current || !w || !h) {
        const longSide = 640;
        const landscape = video.videoWidth >= video.videoHeight;
        w = landscape
          ? longSide
          : Math.round((video.videoWidth / video.videoHeight) * longSide);
        h = landscape
          ? Math.round((video.videoHeight / video.videoWidth) * longSide)
          : longSide;
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
          overlay.width = w;
          overlay.height = h;
        }
      }

      const tLocal0 = performance.now();
      ctx.drawImage(video, 0, 0, w, h);

      let sample = 0;
      const probe = ctx.getImageData(0, 0, Math.min(8, w), Math.min(8, h));
      for (let i = 0; i < probe.data.length; i += 4) {
        sample += probe.data[i] + probe.data[i + 1] + probe.data[i + 2];
      }
      const alive = sample / ((probe.data.length / 4) * 3) > 4;

      frames++;
      const now = performance.now();
      if (now - fpsTs > 1000) {
        setFps(Math.round((frames * 1000) / (now - fpsTs)));
        frames = 0;
        fpsTs = now;
      }

      const zmap = zonesRef.current;
      let localMs = 0;

      if (lockedRef.current && alive && presenceRef.current.hasBaselines()) {
        const frame = ctx.getImageData(0, 0, w, h);
        const snaps = presenceRef.current.update(frame);

        const phaseChanges: Array<{
          key: ZoneKey;
          phase: PresencePhase;
          prev?: PresencePhase;
          score: number;
        }> = [];

        for (const snap of snaps) {
          const key = snap.zone as ZoneKey;
          if (!ZONE_ORDER.includes(key)) continue;
          const prev = prevPhase.current[key];
          const phase = snap.phase;
          if (prev !== phase) {
            prevPhase.current[key] = phase;
            phaseChanges.push({ key, phase, prev, score: snap.score });
          }
        }

        if (phaseChanges.length) {
          setZoneUi((p) => {
            const next = { ...p };
            for (const { key, phase } of phaseChanges) {
              const cur = next[key];
              const keepId =
                phase === 'PRESENT' || phase === 'REMOVING'
                  ? cur?.cards && cur.cards !== 'EMPTY' && cur.cards !== '…'
                    ? cur.cards
                    : 'UNKNOWN'
                  : 'EMPTY';
              next[key] = {
                phase,
                local: phaseLabel(phase),
                cards:
                  phase === 'ABSENT'
                    ? 'EMPTY'
                    : phase === 'CANDIDATE'
                      ? '…'
                      : keepId,
                status: cur?.status || phase.toLowerCase(),
                conf: cur?.conf || 0,
              };
            }
            return next;
          });

          for (const { key, phase, prev, score } of phaseChanges) {
            // Edge: became PRESENT → optional ONE identify
            if (phase === 'PRESENT' && prev !== 'PRESENT' && prev !== 'REMOVING') {
              setLastEvent(`CARD_PRESENT ${ZONE_LABEL[key]}`);
              if (!idRequested.current[key]) {
                scheduleIdentify(key, `present score=${score}`);
              }
            }
            // Edge: fully ABSENT after being present/removing → local clear, 0 Gemini
            if (
              phase === 'ABSENT' &&
              prev &&
              prev !== 'ABSENT' &&
              prev !== 'CANDIDATE'
            ) {
              void onLocalClear(key);
            }
          }
        }
        localMs = performance.now() - tLocal0;
      }

      octx.clearRect(0, 0, w, h);
      for (const key of ZONE_ORDER) {
        const rect = zmap[key];
        if (!rect) continue;
        octx.strokeStyle = ZONE_COLOR[key];
        octx.lineWidth = lockedRef.current ? 3 : 2;
        octx.strokeRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = ZONE_COLOR[key] + '33';
        octx.fillRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = ZONE_COLOR[key];
        octx.font = 'bold 13px Outfit, sans-serif';
        octx.fillText(ZONE_LABEL[key], rect.x + 6, rect.y + 16);
      }

      if (firstTap && !lockedRef.current && previewCorner) {
        const r = normalizeRect(firstTap, previewCorner);
        octx.strokeStyle = '#fff';
        octx.setLineDash([6, 4]);
        octx.strokeRect(r.x, r.y, r.w, r.h);
        octx.setLineDash([]);
      }

      if (now - lastUi > 300) {
        lastUi = now;
        setFrameOk(alive);
        setTiming((t) => ({ ...t, localMs: Math.round(localMs * 10) / 10 }));
        setLogs([...logRef.current]);
        emitMetrics(fps, timing.totalMs);
      }
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [
    running,
    firstTap,
    previewCorner,
    scheduleIdentify,
    onLocalClear,
    emitMetrics,
    fps,
    timing.totalMs,
  ]);

  function canvasPointFromClient(
    el: HTMLCanvasElement,
    clientX: number,
    clientY: number,
  ): Point2D {
    const rect = el.getBoundingClientRect();
    return {
      x: ((clientX - rect.left) / Math.max(1, rect.width)) * (el.width || 1),
      y: ((clientY - rect.top) / Math.max(1, rect.height)) * (el.height || 1),
    };
  }

  function registerTap(el: HTMLCanvasElement, clientX: number, clientY: number) {
    const t = Date.now();
    if (t - lastTapAt.current < 280 || locked) return;
    lastTapAt.current = t;
    if (!currentZone) return;
    const p = canvasPointFromClient(el, clientX, clientY);
    if (tapPhase === 'TL') {
      setFirstTap(p);
      setPreviewCorner(p);
      setTapPhase('BR');
      return;
    }
    if (!firstTap) return;
    const rect = normalizeRect(firstTap, p);
    if (rect.w < 16 || rect.h < 16) {
      setTapPhase('TL');
      setFirstTap(null);
      return;
    }
    setZones((prev) => ({ ...prev, [currentZone]: rect }));
    setFirstTap(null);
    setPreviewCorner(null);
    setTapPhase('TL');
    if (stepIndex < ZONE_ORDER.length - 1) setStepIndex((i) => i + 1);
    else setStepIndex(ZONE_ORDER.length);
  }

  const visionAiLabel =
    providerInfo.vision === 'QUOTA'
      ? 'QUOTA LIMIT'
      : analyzing
        ? 'ANALYSING'
        : providerInfo.vision === 'ONLINE'
          ? 'READY'
          : 'OFFLINE';

  return (
    <div className="camera-shell">
      <h1>CAMERA · LOCAL + GEMINI</h1>
      <div style={{ textAlign: 'center' }}>
        <span className={`status-pill ${connected ? 'ok' : 'bad'}`}>
          {sessionId.toUpperCase()}
        </span>
        <span className={`status-pill ${locked ? 'ok' : 'bad'}`} style={{ marginLeft: 8 }}>
          {locked ? 'LOCK' : 'SETUP'}
        </span>
        <span
          className={`status-pill ${providerInfo.vision === 'ONLINE' ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          {providerInfo.vision}
        </span>
      </div>

      <div className="video-wrap">
        <video ref={videoRef} playsInline muted />
        <canvas ref={canvasRef} className="process-canvas" aria-hidden />
        <canvas
          ref={overlayRef}
          className="overlay"
          onPointerDown={(e) => {
            e.preventDefault();
            registerTap(e.currentTarget, e.clientX, e.clientY);
          }}
          onPointerMove={(e) => {
            if (locked || tapPhase !== 'BR' || !firstTap) return;
            setPreviewCorner(
              canvasPointFromClient(e.currentTarget, e.clientX, e.clientY),
            );
          }}
          onTouchStart={(e) => {
            if (!e.touches[0]) return;
            e.preventDefault();
            registerTap(e.currentTarget, e.touches[0].clientX, e.touches[0].clientY);
          }}
          style={{ touchAction: 'none', pointerEvents: 'auto' }}
        />
      </div>

      <p
        style={{
          margin: 0,
          padding: '0.65rem 0.75rem',
          borderRadius: 10,
          background: locked ? 'rgba(61,155,110,0.2)' : 'rgba(212,181,106,0.15)',
          border: `1px solid ${locked ? 'var(--ok)' : 'var(--gold)'}`,
          fontWeight: 600,
        }}
      >
        {stepHelp}
      </p>

      {/* Pipeline panel */}
      <div className="diag-panel">
        <div className="diag-row">
          <span>CAMERA</span>
          <strong className={frameOk ? 'ok' : 'bad'}>
            {frameOk ? `ONLINE · ${fps || '—'} FPS` : '…'}
          </strong>
        </div>
        {ZONE_ORDER.map((key) => {
          const u = zoneUi[key];
          return (
            <div className="diag-row" key={key}>
              <span>{ZONE_LABEL[key]}</span>
              <strong>
                {analyzing === key
                  ? 'ANALYSING…'
                  : u
                    ? `${phaseLabel(u.phase)} · ${u.cards}`
                    : 'EMPTY'}
              </strong>
            </div>
          );
        })}
        <div className="diag-row">
          <span>VISION AI</span>
          <strong
            className={
              providerInfo.vision === 'QUOTA'
                ? 'bad'
                : providerInfo.vision === 'ONLINE'
                  ? 'ok'
                  : 'bad'
            }
          >
            {visionAiLabel}
          </strong>
        </div>
        <div className="diag-row">
          <span>LIVE ID</span>
          <strong className={liveId ? 'ok' : undefined}>{liveId ? 'ON' : 'OFF'}</strong>
        </div>
        <div className="diag-row">
          <span>MODEL</span>
          <strong>{providerInfo.model}</strong>
        </div>
        <div className="diag-row">
          <span>HTTP</span>
          <strong className={httpStatus === 200 ? 'ok' : httpStatus ? 'bad' : undefined}>
            {httpStatus ?? '—'}
          </strong>
        </div>
        <div className="diag-row">
          <span>API CALLS</span>
          <strong>{apiCalls}</strong>
        </div>
        <div className="diag-row">
          <span>LAST EVENT</span>
          <strong>{lastEvent}</strong>
        </div>
        <div className="diag-row">
          <span>LOCAL</span>
          <strong>{timing.localMs} ms</strong>
        </div>
        <div className="diag-row">
          <span>CROP</span>
          <strong>{timing.cropMs} ms</strong>
        </div>
        <div className="diag-row">
          <span>GEMINI</span>
          <strong>{timing.geminiMs} ms</strong>
        </div>
        <div className="diag-row">
          <span>TOTAL LATENCY</span>
          <strong>
            {timing.totalMs ? `${(timing.totalMs / 1000).toFixed(3)} s` : '—'}
          </strong>
        </div>
        <div className="diag-row">
          <span>KEY</span>
          <strong className={providerInfo.hasKey ? 'ok' : 'bad'}>
            {providerInfo.hasKey ? 'OK' : 'MISSING'}
          </strong>
        </div>
      </div>

      <div className="presence-board">
        {ZONE_ORDER.map((key) => {
          const u = zoneUi[key];
          const present = u && u.phase !== 'ABSENT' && u.phase !== 'EMPTY';
          return (
            <div
              key={key}
              className={`presence-card ${present ? 'present' : 'absent'}`}
            >
              <div className="presence-title">{ZONE_LABEL[key]}</div>
              <div className="presence-state">
                {analyzing === key ? '…' : u?.cards || 'EMPTY'}
              </div>
              <div className="presence-meta">
                {u ? phaseLabel(u.phase) : 'EMPTY'}
                {u?.conf ? ` · ${Math.round(u.conf * 100)}%` : ''}
              </div>
            </div>
          );
        })}
      </div>

      <div className="gemini-sent">
        <div className="crop-label">
          IMAGE ENVOYÉE {sentPreview ? `(${ZONE_LABEL[sentPreview.zone]})` : ''}
        </div>
        {sentPreview ? (
          <>
            <img
              src={sentPreview.dataUrl}
              alt="crop envoyé à Gemini"
              className="gemini-sent-img"
            />
            <div className="presence-meta">
              {sentPreview.width}×{sentPreview.height} · JPEG · {sentPreview.bytes} bytes
            </div>
          </>
        ) : (
          <div className="presence-meta">
            Aucune requête — TEST GEMINI ou Live ID + pose carte
          </div>
        )}
      </div>

      <p style={{ margin: 0, fontSize: '0.85rem' }}>{diag}</p>

      {parsedLine && (
        <div className="diag-log">
          <div style={{ color: '#d4b56a' }}>PARSED</div>
          <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{parsedLine}</pre>
        </div>
      )}

      {rawResponse && (
        <div className="diag-log">
          <div style={{ color: '#d4b56a' }}>RAW RESPONSE</div>
          <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{rawResponse}</pre>
        </div>
      )}

      <div className="diag-log">
        {logs.map((l, i) => (
          <div key={`${i}-${l.slice(0, 16)}`}>{l}</div>
        ))}
      </div>

      <div className="actions">
        {!running && (
          <button className="btn btn-primary" onClick={() => void startCamera()}>
            Démarrer caméra
          </button>
        )}
        {!locked && allZonesReady && (
          <button className="btn btn-primary" onClick={lockZones}>
            VERROUILLER (table vide)
          </button>
        )}
        <button className="btn btn-primary" onClick={() => void testCardToCroupier()}>
          TEST CARD → CROUPIER
        </button>
        {locked && (
          <button className="btn" onClick={testGemini}>
            TEST GEMINI (P1)
          </button>
        )}
        {locked && (
          <button
            className="btn"
            onClick={() => {
              const canvas = canvasRef.current;
              const video = videoRef.current;
              if (!canvas) return;
              const ctx = canvas.getContext('2d', { willReadFrequently: true });
              if (!ctx) return;
              if (video?.videoWidth) ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
              const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
              presenceRef.current.captureBaselines(
                frame,
                ZONE_ORDER.map((z) => ({
                  zone: z as ZoneId,
                  rect: zones[z]!,
                })),
              );
              idRequested.current = {};
              prevPhase.current = {};
              setDiag('Baseline vide OK');
            }}
          >
            BASELINE VIDE
          </button>
        )}
        <button
          className="btn btn-ghost"
          onClick={() => {
            setLocked(false);
            presenceRef.current.clear();
            setZones({});
            setStepIndex(0);
            idRequested.current = {};
            prevPhase.current = {};
            try {
              localStorage.removeItem(storageKey(sessionId));
            } catch {
              /* ignore */
            }
          }}
        >
          RECALIBRER
        </button>
      </div>

      {providerInfo.vision === 'QUOTA' && (
        <p style={{ color: '#c45c5c', fontSize: '0.85rem' }}>
          GEMINI QUOTA EXCEEDED — caméra + présence locales OK. Card ID = UNKNOWN jusqu’au
          reset quota. Ne pas spam TEST GEMINI.
        </p>
      )}
      {!providerInfo.hasKey && (
        <p style={{ color: '#c45c5c', fontSize: '0.85rem' }}>
          Ajoute <code>GEMINI_API_KEY</code> dans Render → Environment.
        </p>
      )}
    </div>
  );
}
