import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import type { ZoneId } from '@bk/shared';
import {
  VisionPipeline,
  ZonePresenceTracker,
  normalizeRect,
  type Point2D,
  type Rect,
  type ZonePresenceSnapshot,
} from '@bk/vision';
import { useSessionSocket } from '../hooks/useSessionSocket';
import {
  analyzeZoneCrop,
  averageHash,
  cropToJpegBase64,
  fetchVisionStatus,
  hamming,
  type VisionAnalyzeResponse,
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

interface StoredZones {
  zones: Partial<Record<ZoneKey, Rect>>;
  imageSize: { width: number; height: number };
}

interface ZoneVisionUi {
  status: string;
  cards: Array<{ code: string; confidence: number }>;
  confidence: number;
  phase?: string;
  score?: number;
}

function storageKey(sessionId: string) {
  return `bk_zones_v3_${sessionId.toUpperCase()}`;
}

export function CameraPage() {
  const { sessionId = '' } = useParams();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const cropRefs = useRef<Partial<Record<ZoneKey, HTMLCanvasElement | null>>>({});
  const pipelineRef = useRef<VisionPipeline | null>(null);
  const presenceRef = useRef(
    new ZonePresenceTracker({
      enterScore: 10,
      exitScore: 6,
      confirmFrames: 3,
      clearFrames: 3,
    }),
  );
  const zonesRef = useRef<Partial<Record<ZoneKey, Rect>>>({});
  const lockedRef = useRef(false);
  const pendingAi = useRef<Set<ZoneKey>>(new Set());
  const lastHash = useRef<Partial<Record<ZoneKey, string>>>({});
  const lastSentPhase = useRef<Partial<Record<ZoneKey, string>>>({});
  const debugLog = useRef<string[]>([]);
  const rafRef = useRef(0);
  const lastTapAt = useRef(0);
  const frameCount = useRef(0);

  const [running, setRunning] = useState(false);
  const [locked, setLocked] = useState(false);
  const [debugVision, setDebugVision] = useState(true);
  const [diag, setDiag] = useState('Démarre la caméra');
  const [stepIndex, setStepIndex] = useState(0);
  const [tapPhase, setTapPhase] = useState<'TL' | 'BR'>('TL');
  const [firstTap, setFirstTap] = useState<Point2D | null>(null);
  const [zones, setZones] = useState<Partial<Record<ZoneKey, Rect>>>({});
  const [previewCorner, setPreviewCorner] = useState<Point2D | null>(null);
  const [snapshots, setSnapshots] = useState<ZonePresenceSnapshot[]>([]);
  const [visionUi, setVisionUi] = useState<Partial<Record<ZoneKey, ZoneVisionUi>>>({});
  const [providerInfo, setProviderInfo] = useState({
    ready: false,
    provider: '…',
    model: '…',
    hasKey: false,
  });
  const [apiCalls, setApiCalls] = useState(0);
  const [lastAnalysis, setLastAnalysis] = useState('—');
  const [lastJson, setLastJson] = useState('');
  const [logs, setLogs] = useState<string[]>([]);
  const [frameOk, setFrameOk] = useState(false);
  const [fps, setFps] = useState(0);

  const { connected, emitCalibration, emitMetrics } = useSessionSocket(
    sessionId.toUpperCase(),
    'CAMERA',
  );

  const currentZone = ZONE_ORDER[stepIndex] as ZoneKey | undefined;
  const allZonesReady = ZONE_ORDER.every((z) => zones[z]);

  const pushLog = useCallback((line: string) => {
    const stamp = new Date().toISOString().slice(11, 19);
    debugLog.current = [`${stamp} ${line}`, ...debugLog.current].slice(0, 16);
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
        setProviderInfo({
          ready: s.ready,
          provider: s.provider,
          model: s.model,
          hasKey: s.hasGeminiKey || s.hasOpenAIKey,
        });
        pushLog(
          `VISION ${s.provider}/${s.model} ready=${s.ready} keys=${s.hasGeminiKey || s.hasOpenAIKey}`,
        );
      })
      .catch((e) => pushLog(`VISION status error: ${e}`));

    try {
      const raw = localStorage.getItem(storageKey(sessionId));
      if (raw) {
        const stored = JSON.parse(raw) as StoredZones;
        if (stored?.zones && ZONE_ORDER.every((z) => stored.zones[z])) {
          setZones(stored.zones);
          setStepIndex(ZONE_ORDER.length);
          setDiag('Zones mémorisées — caméra puis VERROUILLER (table vide)');
        }
      }
    } catch {
      /* ignore */
    }
  }, [sessionId, pushLog]);

  const stepHelp = useMemo(() => {
    if (locked) return 'Surveillance locale + Vision AI sur changement de zone';
    if (!currentZone) return 'Zones prêtes — table VIDE puis VERROUILLER';
    const label = ZONE_LABEL[currentZone];
    return tapPhase === 'TL'
      ? `Étape ${stepIndex + 1}/4 — ${label} : coin HAUT-GAUCHE`
      : `Étape ${stepIndex + 1}/4 — ${label} : coin BAS-DROIT`;
  }, [locked, currentZone, tapPhase, stepIndex]);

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
      const applyRatio = () => {
        const wrap = v.parentElement;
        if (!wrap || !v.videoWidth) return;
        wrap.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`;
      };
      if (v.videoWidth) applyRatio();
      else v.onloadedmetadata = applyRatio;
    }
    setRunning(true);
    setDiag(
      allZonesReady
        ? 'Caméra OK — table VIDE puis VERROUILLER'
        : 'Caméra OK — définis les 4 zones',
    );
    pushLog('CAMERA ON');
  }, [allZonesReady, pushLog]);

  const lockZones = useCallback(() => {
    const pipe = pipelineRef.current;
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!pipe || !canvas || !ZONE_ORDER.every((z) => zones[z])) return;

    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (ctx && video?.videoWidth) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    }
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

    const zoneList = ZONE_ORDER.map((z) => ({ zone: z as ZoneId, rect: zones[z]! }));
    const n = empty
      ? presenceRef.current.captureBaselines(empty, zoneList)
      : 0;

    lastHash.current = {};
    lastSentPhase.current = {};
    pendingAi.current.clear();

    setLocked(true);
    setDiag(
      n === 4
        ? 'Zones verrouillées — pose une vraie carte (Vision AI)'
        : 'Baseline incomplète — table vide + VERROUILLER',
    );
    pushLog(`LOCK baselines=${n}`);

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

  const recaptureBaseline = useCallback(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !locked) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    if (video?.videoWidth) ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    presenceRef.current.captureBaselines(
      frame,
      ZONE_ORDER.map((z) => ({ zone: z as ZoneId, rect: zones[z]! })),
    );
    lastHash.current = {};
    setDiag('Baseline vide OK — repose les cartes');
    pushLog('BASELINE recapture');
  }, [locked, zones, pushLog]);

  const resetZones = useCallback(() => {
    pipelineRef.current?.setCalibration(null);
    presenceRef.current.clear();
    setZones({});
    setStepIndex(0);
    setTapPhase('TL');
    setFirstTap(null);
    setLocked(false);
    setVisionUi({});
    setDiag('Recalibrage zones');
    try {
      localStorage.removeItem(storageKey(sessionId));
    } catch {
      /* ignore */
    }
  }, [sessionId]);

  const requestVision = useCallback(
    async (zone: ZoneKey, canvas: HTMLCanvasElement, rect: Rect, reason: string) => {
      if (pendingAi.current.has(zone)) return;
      const hash = averageHash(canvas, rect);
      const prev = lastHash.current[zone];
      if (prev && hamming(prev, hash) <= 3) {
        pushLog(`${zone} skip AI — crop hash identical (${reason})`);
        return;
      }

      pendingAi.current.add(zone);
      pushLog(`${zone} → crop → Vision AI (${reason})`);
      try {
        const b64 = cropToJpegBase64(canvas, rect);
        const out: VisionAnalyzeResponse = await analyzeZoneCrop(
          sessionId.toUpperCase(),
          zone,
          b64,
          'image/jpeg',
        );
        if (out.skipped) {
          pushLog(`${zone} cooldown skip`);
          return;
        }
        lastHash.current[zone] = hash;
        setApiCalls(out.state.apiCalls);
        setLastAnalysis(out.state.lastAnalysis);
        setLastJson(JSON.stringify(out.result, null, 2));
        setProviderInfo((p) => ({
          ...p,
          provider: out.state.provider,
          model: out.state.model,
          ready: out.state.ready,
        }));

        const next: Partial<Record<ZoneKey, ZoneVisionUi>> = {};
        for (const z of ZONE_ORDER) {
          const zs = out.state.zones[z];
          if (!zs) continue;
          next[z] = {
            status: zs.status,
            cards: zs.cards.map((c) => ({
              code: c.code,
              confidence: c.confidence,
            })),
            confidence: zs.confidence,
          };
        }
        setVisionUi((prevUi) => ({ ...prevUi, ...next }));
        pushLog(
          `${zone} JSON status=${out.result.status} cards=[${out.result.cards.map((c) => c.code).join(',')}] conf=${out.result.confidence.toFixed(2)} ${out.result.latencyMs}ms`,
        );
        for (const ev of out.events) {
          pushLog(`EVENT ${ev.type} ${ev.zone} ${ev.card.code}`);
        }
      } catch (e) {
        pushLog(`${zone} AI ERROR: ${e instanceof Error ? e.message : e}`);
      } finally {
        pendingAi.current.delete(zone);
      }
    },
    [sessionId, pushLog],
  );

  // Main loop
  useEffect(() => {
    if (!running) return;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const overlay = overlayRef.current!;
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    const octx = overlay.getContext('2d')!;
    let lastUi = 0;
    let frames = 0;
    let fpsTs = performance.now();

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

      ctx.drawImage(video, 0, 0, w, h);
      const frame = ctx.getImageData(0, 0, w, h);
      let sum = 0;
      for (let i = 0; i < 48; i++) {
        const idx = (i * 131 * 4) % (frame.data.length - 4);
        sum += frame.data[idx] + frame.data[idx + 1] + frame.data[idx + 2];
      }
      const mean = sum / (48 * 3);
      const alive = mean > 4;

      frames++;
      frameCount.current++;
      const now = performance.now();
      if (now - fpsTs > 1000) {
        setFps(Math.round((frames * 1000) / (now - fpsTs)));
        frames = 0;
        fpsTs = now;
      }

      const zmap = zonesRef.current;
      let snaps: ZonePresenceSnapshot[] = [];

      if (lockedRef.current && alive && presenceRef.current.hasBaselines()) {
        snaps = presenceRef.current.update(frame);

        // Trigger Vision AI only on phase transitions / stable presence change
        for (const s of snaps) {
          const zk = s.zone as ZoneKey;
          const rect = zmap[zk];
          if (!rect) continue;
          const prev = lastSentPhase.current[zk];
          const shouldSend =
            (s.phase === 'PRESENT' && prev !== 'PRESENT') ||
            (s.phase === 'ABSENT' && prev === 'PRESENT') ||
            (s.phase === 'PRESENT' &&
              frameCount.current % 45 === 0 &&
              !pendingAi.current.has(zk));

          if (shouldSend) {
            lastSentPhase.current[zk] = s.phase;
            void requestVision(
              zk,
              canvas,
              rect,
              s.phase === 'ABSENT' ? 'removed' : 'appeared/stable',
            );
          } else if (s.phase === 'PRESENT' || s.phase === 'ABSENT') {
            lastSentPhase.current[zk] = s.phase;
          }
        }
      }

      // Draw zones + live crops into thumbnails
      octx.clearRect(0, 0, w, h);
      for (const key of ZONE_ORDER) {
        const rect = zmap[key];
        if (!rect) continue;
        const snap = snaps.find((s) => s.zone === key);
        const vui = visionUi[key]; // may be stale in closure — read from state via overlay labels only every UI tick
        const present = !!snap?.present;
        octx.strokeStyle = present ? '#3d9b6e' : ZONE_COLOR[key];
        octx.lineWidth = lockedRef.current ? 3 : 2;
        octx.strokeRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = (present ? '#3d9b6e' : ZONE_COLOR[key]) + '33';
        octx.fillRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = present ? '#3d9b6e' : ZONE_COLOR[key];
        octx.font = 'bold 13px Outfit, sans-serif';
        octx.fillText(ZONE_LABEL[key], rect.x + 6, rect.y + 16);

        const thumb = cropRefs.current[key];
        if (thumb && lockedRef.current) {
          const tw = 120;
          const th = Math.max(60, Math.round((rect.h / rect.w) * tw));
          if (thumb.width !== tw || thumb.height !== th) {
            thumb.width = tw;
            thumb.height = th;
          }
          const tctx = thumb.getContext('2d');
          tctx?.drawImage(canvas, rect.x, rect.y, rect.w, rect.h, 0, 0, tw, th);
        }
        void vui;
      }

      if (firstTap && !lockedRef.current) {
        octx.fillStyle = '#fff';
        octx.beginPath();
        octx.arc(firstTap.x, firstTap.y, 6, 0, Math.PI * 2);
        octx.fill();
        if (previewCorner) {
          const r = normalizeRect(firstTap, previewCorner);
          octx.strokeStyle = currentZone ? ZONE_COLOR[currentZone] : '#fff';
          octx.setLineDash([6, 4]);
          octx.strokeRect(r.x, r.y, r.w, r.h);
          octx.setLineDash([]);
        }
      }

      if (now - lastUi > 250) {
        lastUi = now;
        setSnapshots(snaps);
        setFrameOk(alive);
        setLogs([...debugLog.current]);
        if (!alive) setDiag('FRAME NOIR');
        else if (lockedRef.current) {
          const parts = ZONE_ORDER.map((z) => {
            const s = snaps.find((x) => x.zone === z);
            return `${ZONE_LABEL[z]}:${s?.present ? 'CHG' : '—'}`;
          });
          setDiag(parts.join(' · '));
        }
        emitMetrics(fps, 0);
      }
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [
    running,
    firstTap,
    previewCorner,
    currentZone,
    requestVision,
    emitMetrics,
    fps,
    visionUi,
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
    if (!currentZone) {
      setDiag('VERROUILLER (table vide)');
      return;
    }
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

  const forceAnalyzeP1 = () => {
    const canvas = canvasRef.current;
    const rect = zones.PLAYER_1;
    if (!canvas || !rect || !locked) return;
    lastHash.current.PLAYER_1 = undefined;
    void requestVision('PLAYER_1', canvas, rect, 'TEST CARTE');
  };

  return (
    <div className="camera-shell">
      <h1>CAMERA · VISION AI</h1>
      <div style={{ textAlign: 'center' }}>
        <span className={`status-pill ${connected ? 'ok' : 'bad'}`}>
          SESSION {sessionId.toUpperCase()}
        </span>
        <span className={`status-pill ${locked ? 'ok' : 'bad'}`} style={{ marginLeft: 8 }}>
          {locked ? 'ZONES LOCK' : 'SETUP'}
        </span>
        <span
          className={`status-pill ${providerInfo.ready && providerInfo.hasKey ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          {providerInfo.provider.toUpperCase()}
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

      {/* Vision AI board */}
      <div className="presence-board">
        {ZONE_ORDER.map((key) => {
          const v = visionUi[key];
          const snap = snapshots.find((s) => s.zone === key);
          const cards = v?.cards?.length
            ? v.cards.map((c) => c.code).join(' ')
            : snap?.present
              ? '…analyse'
              : 'EMPTY';
          return (
            <div
              key={key}
              className={`presence-card ${v?.cards?.length || snap?.present ? 'present' : 'absent'}`}
            >
              <div className="presence-title">{ZONE_LABEL[key]}</div>
              <div className="presence-state">{cards}</div>
              <div className="presence-meta">
                {v
                  ? `${v.status} · ${Math.round((v.confidence || 0) * 100)}%`
                  : `local ${snap?.phase ?? '—'} score ${snap?.score?.toFixed(0) ?? '—'}`}
              </div>
            </div>
          );
        })}
      </div>

      {locked && (
        <div className="crops-grid">
          {ZONE_ORDER.map((key) => (
            <div key={key}>
              <div className="crop-label">{ZONE_LABEL[key]} crop</div>
              <canvas
                ref={(el) => {
                  cropRefs.current[key] = el;
                }}
                className="crop-preview"
              />
            </div>
          ))}
        </div>
      )}

      <div className="diag-panel">
        <div className="diag-row">
          <span>CAMERA</span>
          <strong className={running ? 'ok' : 'bad'}>
            {running ? 'CONNECTED' : 'OFF'}
          </strong>
        </div>
        <div className="diag-row">
          <span>FRAME</span>
          <strong className={frameOk ? 'ok' : 'bad'}>
            {frameOk ? 'RECEIVING' : 'NOIR'}
          </strong>
        </div>
        <div className="diag-row">
          <span>VISION</span>
          <strong className={providerInfo.hasKey ? 'ok' : 'bad'}>
            {providerInfo.hasKey ? 'READY' : 'NO API KEY'}
          </strong>
        </div>
        <div className="diag-row">
          <span>PROVIDER</span>
          <strong>
            {providerInfo.provider} / {providerInfo.model}
          </strong>
        </div>
        <div className="diag-row">
          <span>API CALLS</span>
          <strong>{apiCalls}</strong>
        </div>
        <div className="diag-row">
          <span>FPS</span>
          <strong>{fps || '—'}</strong>
        </div>
      </div>

      <p style={{ margin: 0, fontSize: '0.85rem' }}>
        LAST: {lastAnalysis}
      </p>
      <p style={{ margin: 0, color: 'var(--muted)', fontSize: '0.85rem' }}>{diag}</p>

      {debugVision && (
        <div className="diag-log">
          {logs.map((l, i) => (
            <div key={`${i}-${l.slice(0, 20)}`}>{l}</div>
          ))}
          {lastJson && (
            <>
              <div style={{ marginTop: 8, color: '#d4b56a' }}>LAST JSON</div>
              <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{lastJson}</pre>
            </>
          )}
        </div>
      )}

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
          <>
            <button className="btn btn-primary" onClick={forceAnalyzeP1}>
              TEST CARTE (P1)
            </button>
            <button className="btn" onClick={recaptureBaseline}>
              BASELINE VIDE
            </button>
          </>
        )}
        <button className="btn" onClick={() => setDebugVision((v) => !v)}>
          DEBUG VISION
        </button>
        <button className="btn btn-ghost" onClick={resetZones}>
          RECALIBRER ZONES
        </button>
      </div>

      {!providerInfo.hasKey && (
        <p style={{ color: '#c45c5c', fontSize: '0.85rem' }}>
          Configure <code>GEMINI_API_KEY</code> (ou OPENAI_API_KEY) sur le serveur Render —
          sans clé, aucune carte ne peut être lue.
        </p>
      )}
    </div>
  );
}
