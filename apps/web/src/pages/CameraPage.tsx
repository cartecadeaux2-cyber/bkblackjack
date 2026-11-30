import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import type { ZoneId } from '@bk/shared';
import {
  VisionPipeline,
  ZonePresenceTracker,
  normalizeRect,
  type Point2D,
  type Rect,
} from '@bk/vision';
import { useSessionSocket } from '../hooks/useSessionSocket';
import {
  analyzeZoneCrop,
  buildCropPacket,
  cropDiffScore,
  fetchVisionStatus,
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

/** Local MAD luma threshold — fire change when crop differs from last stable */
const CHANGE_THR = 8;
const STABILIZE_MS = 150;

interface StoredZones {
  zones: Partial<Record<ZoneKey, Rect>>;
  imageSize: { width: number; height: number };
}

interface ZoneUi {
  local: 'EMPTY' | 'CARD PRESENT' | '…';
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
      confirmFrames: 2,
      clearFrames: 3,
    }),
  );
  const zonesRef = useRef<Partial<Record<ZoneKey, Rect>>>({});
  const lockedRef = useRef(false);
  /** Anchor crop luma — updated only after Gemini result or lock */
  const anchorLuma = useRef<Partial<Record<ZoneKey, Float32Array>>>({});
  const armed = useRef<Partial<Record<ZoneKey, boolean>>>({});
  const debounceTimer = useRef<Partial<Record<ZoneKey, number>>>({});
  const abortRef = useRef<Partial<Record<ZoneKey, AbortController>>>({});
  const inFlight = useRef<Partial<Record<ZoneKey, number>>>({});
  const rafRef = useRef(0);
  const lastTapAt = useRef(0);
  const logRef = useRef<string[]>([]);

  const [running, setRunning] = useState(false);
  const [locked, setLocked] = useState(false);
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
    vision: 'OFFLINE' as 'ONLINE' | 'OFFLINE',
    provider: '…',
    model: '…',
    modelStatus: 'UNKNOWN' as 'AVAILABLE' | 'ERROR' | 'UNKNOWN',
    hasKey: false,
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

  const { connected, emitCalibration, emitMetrics } = useSessionSocket(
    sessionId.toUpperCase(),
    'CAMERA',
  );

  const currentZone = ZONE_ORDER[stepIndex] as ZoneKey | undefined;
  const allZonesReady = ZONE_ORDER.every((z) => zones[z]);

  const pushLog = useCallback((line: string) => {
    const stamp = new Date().toISOString().slice(11, 19);
    logRef.current = [`${stamp} ${line}`, ...logRef.current].slice(0, 20);
  }, []);

  useEffect(() => {
    lockedRef.current = locked;
  }, [locked]);
  useEffect(() => {
    zonesRef.current = zones;
  }, [zones]);

  useEffect(() => {
    pipelineRef.current = new VisionPipeline();
    void fetchVisionStatus()
      .then((s) => {
        const online = Boolean(s.online ?? s.ready);
        setProviderInfo({
          ready: s.ready,
          online,
          vision: s.vision ?? (online ? 'ONLINE' : 'OFFLINE'),
          provider: s.provider,
          model: s.model,
          modelStatus: s.modelStatus ?? (online ? 'AVAILABLE' : 'ERROR'),
          hasKey: s.hasGeminiKey || s.hasOpenAIKey,
        });
        pushLog(
          `GEMINI MODEL=${s.model} STATUS=${s.modelStatus ?? '?'} VISION=${s.vision ?? '?'}`,
        );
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
    if (locked) return 'Change local → Gemini (1 zone). Caméra non bloquée.';
    if (!currentZone) return 'Table VIDE → VERROUILLER';
    return tapPhase === 'TL'
      ? `${ZONE_LABEL[currentZone]} : HAUT-GAUCHE`
      : `${ZONE_LABEL[currentZone]} : BAS-DROIT`;
  }, [locked, currentZone, tapPhase]);

  const startCamera = useCallback(async () => {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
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
    anchorLuma.current = {};
    armed.current = {};
    setLocked(true);
    setDiag('Lock OK — pose une carte (Gemini sur changement)');
    pushLog('ZONES LOCK');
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
    async (zone: ZoneKey, reason: string) => {
      const canvas = canvasRef.current;
      const rect = zonesRef.current[zone];
      if (!canvas || !rect) return;

      // Cancel previous in-flight for this zone (keep latest)
      abortRef.current[zone]?.abort();
      const ac = new AbortController();
      abortRef.current[zone] = ac;
      const seq = (inFlight.current[zone] ?? 0) + 1;
      inFlight.current[zone] = seq;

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
        if (inFlight.current[zone] !== seq) return; // superseded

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
        setApiCalls(out.state.apiCalls);
        const totalMs = Math.round(packet.cropMs + (rawObj?.httpMs ?? geminiMs));
        setTiming({
          localMs: Math.round((performance.now() - tLocal - packet.cropMs - geminiMs) * 10) / 10,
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
                .map((c) => `${c.code} (${Math.round((c.confidence || out.result.confidence) * 100)}%)`)
                .join(' ')}`;
        setParsedLine(pretty);

        setZoneUi((prev) => ({
          ...prev,
          [zone]: {
            local:
              out.result.status === 'empty'
                ? 'EMPTY'
                : out.result.cards.length
                  ? 'CARD PRESENT'
                  : '…',
            cards,
            status: out.result.status,
            conf: out.result.confidence,
          },
        }));
        setZoneUi((prev) => {
          const next = { ...prev };
          for (const z of ZONE_ORDER) {
            const zs = out.state.zones[z];
            if (!zs) continue;
            next[z] = {
              local: zs.cards.length ? 'CARD PRESENT' : 'EMPTY',
              cards: zs.cards.map((c) => c.code).join(' ') || 'EMPTY',
              status: zs.status,
              conf: zs.confidence,
            };
          }
          return next;
        });

        const canvasNow = canvasRef.current;
        const rectNow = zonesRef.current[zone];
        if (canvasNow && rectNow) {
          const { luma } = cropDiffScore(canvasNow, rectNow, null);
          anchorLuma.current[zone] = luma;
          armed.current[zone] = false;
        }

        pushLog(
          `${zone} ← ${out.result.status} [${out.result.cards.map((c) => c.code).join(',')}] ${geminiMs}ms`,
        );
        setDiag(
          `${ZONE_LABEL[zone]} → ${cards}${confPct ? ` ${confPct}%` : ''} · TOTAL ${(totalMs / 1000).toFixed(3)}s`,
        );
      } catch (e) {
        if ((e as Error).name === 'AbortError') return;
        const err = e as Error & { httpStatus?: number; body?: unknown };
        const msg = String(err.message);
        const m404 = /HTTP (\d+)/.exec(msg);
        setHttpStatus(m404 ? Number(m404[1]) : err.httpStatus ?? null);
        setRawResponse(msg);
        setParsedLine('');
        if (/VISION OFFLINE|HTTP 404/.test(msg)) {
          setProviderInfo((p) => ({
            ...p,
            online: false,
            vision: 'OFFLINE',
            modelStatus: 'ERROR',
            ready: false,
          }));
        }
        pushLog(`${zone} ERROR ${msg}`);
        setDiag(`Erreur Gemini: ${msg}`);
      } finally {
        if (inFlight.current[zone] === seq) setAnalyzing(null);
        setLogs([...logRef.current]);
      }
    },
    [sessionId, pushLog],
  );

  const scheduleGemini = useCallback(
    (zone: ZoneKey, reason: string) => {
      if (providerInfo.vision === 'OFFLINE' && providerInfo.modelStatus === 'ERROR') {
        return;
      }
      const prev = debounceTimer.current[zone];
      if (prev) window.clearTimeout(prev);
      debounceTimer.current[zone] = window.setTimeout(() => {
        void runGemini(zone, reason);
      }, STABILIZE_MS);
    },
    [runGemini, providerInfo.vision, providerInfo.modelStatus],
  );

  const testGemini = useCallback(() => {
    const z: ZoneKey = 'PLAYER_1';
    if (!zonesRef.current[z] || !lockedRef.current) {
      setDiag('Verrouille les zones d’abord');
      return;
    }
    void runGemini(z, 'TEST GEMINI');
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
      const frame = ctx.getImageData(0, 0, Math.min(8, w), Math.min(8, h));
      for (let i = 0; i < frame.data.length; i += 4) {
        sample += frame.data[i] + frame.data[i + 1] + frame.data[i + 2];
      }
      const alive = sample / ((frame.data.length / 4) * 3) > 4;

      frames++;
      const now = performance.now();
      if (now - fpsTs > 1000) {
        setFps(Math.round((frames * 1000) / (now - fpsTs)));
        frames = 0;
        fpsTs = now;
      }

      const zmap = zonesRef.current;
      let localMs = 0;

      if (lockedRef.current && alive) {
        // Presence for UI label
        const snaps = presenceRef.current.hasBaselines()
          ? presenceRef.current.update(ctx.getImageData(0, 0, w, h))
          : [];

        for (const key of ZONE_ORDER) {
          const rect = zmap[key];
          if (!rect) continue;
          const { score, luma } = cropDiffScore(
            canvas,
            rect,
            anchorLuma.current[key] ?? null,
          );
          if (!anchorLuma.current[key]) {
            anchorLuma.current[key] = luma;
            continue;
          }

          if (score >= CHANGE_THR) {
            if (!armed.current[key]) {
              armed.current[key] = true;
              scheduleGemini(key, `diff=${score.toFixed(1)}`);
              setZoneUi((prev) => ({
                ...prev,
                [key]: {
                  local: 'CARD PRESENT',
                  cards: prev[key]?.cards || '…',
                  status: 'pending',
                  conf: prev[key]?.conf || 0,
                },
              }));
            }
          } else {
            armed.current[key] = false;
          }
          void snaps;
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
  }, [running, firstTap, previewCorner, scheduleGemini, emitMetrics, fps, timing.totalMs]);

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

  return (
    <div className="camera-shell">
      <h1>CAMERA · GEMINI</h1>
      <div style={{ textAlign: 'center' }}>
        <span className={`status-pill ${connected ? 'ok' : 'bad'}`}>
          {sessionId.toUpperCase()}
        </span>
        <span className={`status-pill ${locked ? 'ok' : 'bad'}`} style={{ marginLeft: 8 }}>
          {locked ? 'LOCK' : 'SETUP'}
        </span>
        <span
          className={`status-pill ${providerInfo.hasKey ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          {providerInfo.model}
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

      <div className="presence-board">
        {ZONE_ORDER.map((key) => {
          const u = zoneUi[key];
          return (
            <div
              key={key}
              className={`presence-card ${u?.cards && u.cards !== 'EMPTY' ? 'present' : 'absent'}`}
            >
              <div className="presence-title">{ZONE_LABEL[key]}</div>
              <div className="presence-state">
                {analyzing === key ? '…' : u?.cards || 'EMPTY'}
              </div>
              <div className="presence-meta">
                {u?.local || '—'}
                {u ? ` · ${u.status} ${Math.round((u.conf || 0) * 100)}%` : ''}
              </div>
            </div>
          );
        })}
      </div>

      {/* EXACT image sent to Gemini */}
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
          <div className="presence-meta">Aucune requête encore — pose une carte ou TEST GEMINI</div>
        )}
      </div>

      <div className="diag-panel">
        <div className="diag-row">
          <span>VISION</span>
          <strong className={providerInfo.vision === 'ONLINE' ? 'ok' : 'bad'}>
            {providerInfo.vision}
          </strong>
        </div>
        <div className="diag-row">
          <span>MODEL</span>
          <strong>{providerInfo.model}</strong>
        </div>
        <div className="diag-row">
          <span>MODEL STATUS</span>
          <strong className={providerInfo.modelStatus === 'AVAILABLE' ? 'ok' : 'bad'}>
            {providerInfo.modelStatus}
          </strong>
        </div>
        <div className="diag-row">
          <span>HTTP</span>
          <strong className={httpStatus === 200 ? 'ok' : httpStatus ? 'bad' : undefined}>
            {httpStatus ?? '—'}
          </strong>
        </div>
        <div className="diag-row">
          <span>FPS</span>
          <strong>{fps || '—'}</strong>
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
            {timing.totalMs
              ? `${(timing.totalMs / 1000).toFixed(3)} s`
              : '—'}
          </strong>
        </div>
        <div className="diag-row">
          <span>API CALLS</span>
          <strong>{apiCalls}</strong>
        </div>
        <div className="diag-row">
          <span>FRAME</span>
          <strong className={frameOk ? 'ok' : 'bad'}>{frameOk ? 'OK' : 'NOIR'}</strong>
        </div>
        <div className="diag-row">
          <span>KEY</span>
          <strong className={providerInfo.hasKey ? 'ok' : 'bad'}>
            {providerInfo.hasKey ? 'OK' : 'MISSING'}
          </strong>
        </div>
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
        {locked && (
          <button className="btn btn-primary" onClick={testGemini}>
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
              anchorLuma.current = {};
              armed.current = {};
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
            anchorLuma.current = {};
            armed.current = {};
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

      {!providerInfo.hasKey && (
        <p style={{ color: '#c45c5c', fontSize: '0.85rem' }}>
          Ajoute <code>GEMINI_API_KEY</code> dans Render → Environment.
        </p>
      )}
    </div>
  );
}
