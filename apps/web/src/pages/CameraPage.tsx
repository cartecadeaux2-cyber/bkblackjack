import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import type { ZoneId } from '@bk/shared';
import {
  VisionPipeline,
  normalizeRect,
  type Point2D,
  type Rect,
} from '@bk/vision';
import { useSessionSocket } from '../hooks/useSessionSocket';
import { YoloCardModel, type YoloCardHit } from '../vision/yoloCards';

type ZoneKey = 'DEALER' | 'PLAYER_1' | 'PLAYER_2' | 'PLAYER_3';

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

interface DiagState {
  camera: 'ON' | 'OFF';
  frame: 'OK' | 'NOIR' | '—';
  frameMean: number;
  yolo: 'ON' | 'LOADING' | 'ERROR' | 'OFF';
  yoloError: string;
  detections: number;
  yoloHits: number;
  rawMaxScore: number;
  inferenceMs: number;
  lastLog: string[];
}

const EMPTY_DIAG: DiagState = {
  camera: 'OFF',
  frame: '—',
  frameMean: 0,
  yolo: 'LOADING',
  yoloError: '',
  detections: 0,
  yoloHits: 0,
  rawMaxScore: 0,
  inferenceMs: 0,
  lastLog: [],
};

export function CameraPage() {
  const { sessionId = '' } = useParams();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const pipelineRef = useRef<VisionPipeline | null>(null);
  const yoloRef = useRef<YoloCardModel | null>(null);
  const yoloHitsRef = useRef<YoloCardHit[]>([]);
  const yoloBusyRef = useRef(false);
  const frameCountRef = useRef(0);
  const logRef = useRef<string[]>([]);
  const rafRef = useRef<number>(0);
  const zonesRef = useRef<Partial<Record<ZoneKey, Rect>>>({});
  const lastTapAt = useRef(0);

  const [running, setRunning] = useState(false);
  const [yoloReady, setYoloReady] = useState(false);
  const [metrics, setMetrics] = useState({ fps: 0, latencyMs: 0, detections: 0, tracks: 0 });
  const [locked, setLocked] = useState(false);
  const [diag, setDiag] = useState('Démarre la caméra, puis définis les zones');
  const [pipeDiag, setPipeDiag] = useState<DiagState>(EMPTY_DIAG);
  const [stepIndex, setStepIndex] = useState(0);
  const [tapPhase, setTapPhase] = useState<'TL' | 'BR'>('TL');
  const [firstTap, setFirstTap] = useState<Point2D | null>(null);
  const [zones, setZones] = useState<Partial<Record<ZoneKey, Rect>>>({});
  const [previewCorner, setPreviewCorner] = useState<Point2D | null>(null);

  const { connected, emitCard, emitMarker, emitMetrics, emitCalibration } = useSessionSocket(
    sessionId.toUpperCase(),
    'CAMERA',
  );

  const currentZone = ZONE_ORDER[stepIndex] as ZoneKey | undefined;
  const allZonesReady = ZONE_ORDER.every((z) => zones[z]);

  const pushLog = useCallback((line: string) => {
    const stamp = new Date().toISOString().slice(11, 19);
    const entry = `${stamp} ${line}`;
    logRef.current = [entry, ...logRef.current].slice(0, 12);
    console.log('[BK-CV]', line);
  }, []);

  const stepHelp = useMemo(() => {
    if (locked) return 'Détection YOLO active (crop par zone)';
    if (!currentZone) {
      return 'Zones prêtes — enlève les cartes, puis VERROUILLER';
    }
    const label = ZONE_LABEL[currentZone];
    if (tapPhase === 'TL') {
      return `Étape ${stepIndex + 1}/4 — ${label} : touche le coin HAUT-GAUCHE`;
    }
    return `Étape ${stepIndex + 1}/4 — ${label} : touche le coin BAS-DROIT`;
  }, [locked, currentZone, tapPhase, stepIndex]);

  useEffect(() => {
    pipelineRef.current = new VisionPipeline();
    zonesRef.current = zones;
    const yolo = new YoloCardModel({ confThr: 0.12 });
    yoloRef.current = yolo;
    setPipeDiag((d) => ({ ...d, yolo: 'LOADING' }));
    pushLog('YOLO load start → /models/playing-cards.onnx');
    void yolo
      .load('/models/playing-cards.onnx')
      .then(() => {
        setYoloReady(true);
        setPipeDiag((d) => ({ ...d, yolo: 'ON', yoloError: '' }));
        pushLog('YOLO ON — playing-cards.onnx (52 classes, imgsz=320)');
        setDiag((d) => (d.includes('YOLO') ? d : `${d} · YOLO OK`));
      })
      .catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        console.warn('YOLO load failed', err);
        setPipeDiag((d) => ({ ...d, yolo: 'ERROR', yoloError: msg }));
        pushLog(`YOLO ERROR load: ${msg}`);
        setDiag((d) => `${d} · YOLO off`);
      });
  }, [pushLog]);

  useEffect(() => {
    zonesRef.current = zones;
  }, [zones]);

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
    setPipeDiag((d) => ({ ...d, camera: 'ON' }));
    pushLog(`CAMERA ON ${stream.getVideoTracks()[0]?.label || ''}`);
    setDiag('Caméra OK — définis BANQUE puis P1 P2 P3');
  }, [pushLog]);

  const lockZones = useCallback(() => {
    const pipe = pipelineRef.current;
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!pipe || !canvas) return;
    if (!ZONE_ORDER.every((z) => zones[z])) {
      setDiag('Il manque une zone — finis les 4 rectangles');
      return;
    }
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (ctx && video && video.videoWidth) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    }
    const emptyFrame = ctx
      ? ctx.getImageData(0, 0, canvas.width, canvas.height)
      : null;
    const payload: Partial<Record<ZoneId, Rect>> = {
      DEALER: zones.DEALER,
      PLAYER_1: zones.PLAYER_1,
      PLAYER_2: zones.PLAYER_2,
      PLAYER_3: zones.PLAYER_3,
    };
    const cal = pipe.calibrateFromImageZones(
      payload,
      { width: canvas.width, height: canvas.height },
      emptyFrame,
    );
    setLocked(true);
    yoloHitsRef.current = [];
    pushLog(
      `ZONES LOCK ${canvas.width}x${canvas.height} baseline=${pipe.hasBaselines() ? 'yes' : 'no'}`,
    );
    setDiag(
      pipe.hasBaselines()
        ? 'Baseline OK — pose une carte (YOLO scanne chaque zone)'
        : 'Zones OK — pose une carte',
    );
    emitCalibration({
      homography: cal.homography,
      zones: cal.zones,
      imageSize: cal.imageSize,
      manualImageZones: true,
    });
    try {
      localStorage.setItem(
        `bk_zones_${sessionId.toUpperCase()}`,
        JSON.stringify({ zones, imageSize: cal.imageSize }),
      );
    } catch {
      /* ignore */
    }
  }, [zones, emitCalibration, sessionId, pushLog]);

  const recaptureBaseline = useCallback(() => {
    const pipe = pipelineRef.current;
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!pipe || !canvas || !locked) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    if (video && video.videoWidth) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    }
    const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const ok = pipe.captureEmptyBaselines(frame);
    pipe.resetTracking();
    yoloHitsRef.current = [];
    pushLog(`BASELINE recapture ok=${ok}`);
    setDiag(
      ok
        ? 'Nouvelle baseline (table vide) — repose les cartes'
        : 'Baseline échouée — recalibre',
    );
  }, [locked, pushLog]);

  const resetZones = useCallback(() => {
    pipelineRef.current?.setCalibration(null);
    pipelineRef.current?.resetTracking();
    yoloHitsRef.current = [];
    setZones({});
    setStepIndex(0);
    setTapPhase('TL');
    setFirstTap(null);
    setPreviewCorner(null);
    setLocked(false);
    setDiag('Recalibrage — touche coin HAUT-GAUCHE de la BANQUE');
    pushLog('RECALIBRER');
    try {
      localStorage.removeItem(`bk_zones_${sessionId.toUpperCase()}`);
    } catch {
      /* ignore */
    }
  }, [sessionId, pushLog]);

  useEffect(() => {
    if (!running) return;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const overlay = overlayRef.current!;
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    const octx = overlay.getContext('2d')!;
    let lastMetricsEmit = 0;
    let lastUi = 0;

    const loop = () => {
      rafRef.current = requestAnimationFrame(loop);
      if (video.readyState < 2) return;
      if (!video.videoWidth) return;

      let w = canvas.width;
      let h = canvas.height;
      if (!locked || !w || !h) {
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

      let sampleSum = 0;
      for (let i = 0; i < 64; i++) {
        const idx = (i * 97 * 4) % (frame.data.length - 4);
        sampleSum += frame.data[idx] + frame.data[idx + 1] + frame.data[idx + 2];
      }
      const frameMean = sampleSum / (64 * 3);
      const frameAlive = frameMean > 4;

      const pipe = pipelineRef.current;
      if (!pipe) return;

      frameCountRef.current += 1;
      const yolo = yoloRef.current;
      const zmap = zonesRef.current;

      // YOLO every 3rd frame on each locked zone crop
      if (
        locked &&
        yolo?.ready &&
        !yoloBusyRef.current &&
        frameAlive &&
        frameCountRef.current % 3 === 0
      ) {
        const zoneList = ZONE_ORDER.filter((z) => zmap[z]).map((z) => ({
          zone: z as ZoneId,
          rect: zmap[z]!,
        }));
        yoloBusyRef.current = true;
        pushLog(
          `frame reçue ${w}x${h} mean=${frameMean.toFixed(1)} → preprocessing ${zoneList.length} ROI`,
        );
        void yolo
          .detectZones(frame, zoneList)
          .then((hits) => {
            yoloHitsRef.current = hits;
            const dbg = yolo.getLastDebug();
            const lines = hits.map(
              (h) =>
                `${h.zone} ${h.label} ${(h.confidence * 100).toFixed(0)}% @(${Math.round(h.bbox.x)},${Math.round(h.bbox.y)})`,
            );
            pushLog(
              `inference YOLO ${dbg?.inferenceMs ?? '?'}ms maxScore=${(dbg?.rawMaxScore ?? 0).toFixed(3)} → détections=${hits.length}`,
            );
            if (lines.length) {
              pushLog(`coords/zones: ${lines.join(' | ')}`);
            } else if (dbg?.perRoi?.length) {
              pushLog(
                `0 hit — ROI scores: ${dbg.perRoi.map((r) => `${r.zone}:${r.maxScore}`).join(' ')}`,
              );
            }
          })
          .catch((err) => {
            pushLog(`YOLO infer ERROR: ${err instanceof Error ? err.message : err}`);
          })
          .finally(() => {
            yoloBusyRef.current = false;
          });
      }

      const yoloHits = locked ? yoloHitsRef.current : [];
      const result = pipe.processFrame(frame, {
        extraDetections: yoloHits.map((h) => h.candidate),
        labels: yoloHits.map((h) => ({
          bbox: h.bbox,
          rank: h.rank,
          suit: h.suit,
          confidence: h.confidence,
        })),
      });

      // Prefer YOLO count for DETECTIONS metric when available
      const detCount = Math.max(result.metrics.detections, yoloHits.length);

      const nowUi = performance.now();
      if (nowUi - lastUi > 300) {
        lastUi = nowUi;
        setMetrics({
          fps: result.metrics.fps,
          latencyMs: result.metrics.latencyMs,
          detections: detCount,
          tracks: result.tracks.length,
        });
        const yoloDbg = yoloRef.current?.getLastDebug();
        setPipeDiag({
          camera: 'ON',
          frame: frameAlive ? 'OK' : 'NOIR',
          frameMean: Math.round(frameMean * 10) / 10,
          yolo: yoloReady ? 'ON' : yoloRef.current?.ready ? 'ON' : 'LOADING',
          yoloError: yoloDbg?.error || '',
          detections: detCount,
          yoloHits: yoloHits.length,
          rawMaxScore: yoloDbg?.rawMaxScore ?? 0,
          inferenceMs: yoloDbg?.inferenceMs ?? 0,
          lastLog: [...logRef.current],
        });

        if (!frameAlive) {
          setDiag('FRAME NOIR — recharge la page caméra');
        } else if (locked && yoloHits.length > 0) {
          const top = yoloHits[0];
          setDiag(
            `YOLO ${top.zone} → ${top.label} ${Math.round(top.confidence * 100)}% · DET=${detCount}`,
          );
        } else if (locked && result.cards.length > 0) {
          const top = result.cards[0];
          const tag = top.lastKnownCard
            ? `${top.lastKnownCard.rank}${top.lastKnownCard.suit[0]}`
            : top.status;
          setDiag(`Détecté: ${detCount} · ${top.zone ?? '?'} ${tag}`);
        } else if (locked) {
          const scores = pipe.getZoneScores();
          const best = [...scores].sort((a, b) => b.score - a.score)[0];
          setDiag(
            best
              ? `Scan ${ZONE_LABEL[best.zone as ZoneKey] ?? best.zone} score ${best.score.toFixed(1)} · YOLO ${yoloHits.length} (max ${(yoloDbg?.rawMaxScore ?? 0).toFixed(2)})`
              : `En attente carte · YOLO ${yoloReady ? 'ON' : '…'}`,
          );
        }
      }

      octx.clearRect(0, 0, w, h);

      const scores = locked ? pipe.getZoneScores() : [];
      const scoreByZone = new Map(scores.map((s) => [s.zone, s]));
      for (const key of ZONE_ORDER) {
        const rect = zmap[key];
        if (!rect) continue;
        const sc = scoreByZone.get(key);
        const yoloInZone = yoloHits.filter((h) => h.zone === key);
        const present = !!sc?.present || yoloInZone.length > 0;
        octx.strokeStyle = present ? '#3d9b6e' : ZONE_COLOR[key];
        octx.lineWidth = locked ? 3 : 2;
        octx.strokeRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = (present ? '#3d9b6e' : ZONE_COLOR[key]) + '33';
        octx.fillRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = present ? '#3d9b6e' : ZONE_COLOR[key];
        octx.font = 'bold 14px Outfit, sans-serif';
        octx.fillText(ZONE_LABEL[key], rect.x + 6, rect.y + 18);
        if (locked) {
          octx.font = '11px monospace';
          if (yoloInZone[0]) {
            octx.fillText(
              `CARD ${yoloInZone[0].label} ${(yoloInZone[0].confidence * 100).toFixed(0)}%`,
              rect.x + 6,
              rect.y + 34,
            );
          } else if (sc) {
            octx.fillText(
              `${sc.present ? 'CARD' : 'empty'} ${sc.score.toFixed(1)}`,
              rect.x + 6,
              rect.y + 34,
            );
          }
        }
      }

      if (firstTap && !locked) {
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

      // YOLO boxes (cyan)
      for (const hit of yoloHits) {
        octx.strokeStyle = '#2ec4b6';
        octx.lineWidth = 2;
        octx.strokeRect(hit.bbox.x, hit.bbox.y, hit.bbox.w, hit.bbox.h);
        octx.fillStyle = 'rgba(0,0,0,0.75)';
        octx.fillRect(hit.bbox.x, Math.max(0, hit.bbox.y - 16), 90, 16);
        octx.fillStyle = '#2ec4b6';
        octx.font = '11px monospace';
        octx.fillText(
          `${hit.label} ${Math.round(hit.confidence * 100)}%`,
          hit.bbox.x + 2,
          Math.max(12, hit.bbox.y - 4),
        );
      }

      for (const t of result.cards) {
        if (yoloHits.some((h) => h.zone === t.zone)) continue;
        octx.strokeStyle =
          t.status === 'CONFIRMED'
            ? '#3d9b6e'
            : t.status === 'NEEDS_CONFIRMATION'
              ? '#c45c5c'
              : '#d4b56a';
        octx.lineWidth = 2;
        octx.strokeRect(t.bbox.x, t.bbox.y, t.bbox.w, t.bbox.h);
      }

      for (const ev of result.events) {
        if (ev.type === 'CARD_UPDATE') {
          pushLog(
            `EVENT CARD_UPDATE ${ev.zone} ${ev.status} ${ev.rank ?? '?'}${ev.suit ? '' : ''} conf=${Math.round(ev.confidence * 100)}%`,
          );
          emitCard(ev);
        } else if (ev.type === 'MARKER_ACTION') {
          emitMarker(ev);
        }
      }

      const now = Date.now();
      if (now - lastMetricsEmit > 1000) {
        emitMetrics(result.metrics.fps, result.metrics.latencyMs);
        lastMetricsEmit = now;
      }
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [
    running,
    locked,
    firstTap,
    previewCorner,
    currentZone,
    emitCard,
    emitMarker,
    emitMetrics,
    yoloReady,
    pushLog,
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
    const now = Date.now();
    if (now - lastTapAt.current < 280) return;
    lastTapAt.current = now;
    if (locked) return;
    if (!currentZone) {
      setDiag('4 zones prêtes — appuie sur VERROUILLER en bas');
      return;
    }
    const p = canvasPointFromClient(el, clientX, clientY);
    if (tapPhase === 'TL') {
      setFirstTap(p);
      setPreviewCorner(p);
      setTapPhase('BR');
      setDiag(`${ZONE_LABEL[currentZone]} : maintenant coin BAS-DROIT`);
      return;
    }
    if (!firstTap) {
      setTapPhase('TL');
      return;
    }
    const rect = normalizeRect(firstTap, p);
    if (rect.w < 16 || rect.h < 16) {
      setDiag('Zone trop petite — recommence (haut-gauche)');
      setFirstTap(null);
      setPreviewCorner(null);
      setTapPhase('TL');
      return;
    }
    setZones((prev) => ({ ...prev, [currentZone]: rect }));
    setFirstTap(null);
    setPreviewCorner(null);
    setTapPhase('TL');
    if (stepIndex < ZONE_ORDER.length - 1) {
      const next = ZONE_ORDER[stepIndex + 1];
      setStepIndex((i) => i + 1);
      setDiag(`${ZONE_LABEL[currentZone]} OK → ${ZONE_LABEL[next]} : coin HAUT-GAUCHE`);
    } else {
      setStepIndex(ZONE_ORDER.length);
      setDiag('4 zones prêtes — appuie sur VERROUILLER');
    }
  }

  function onPointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    e.preventDefault();
    e.stopPropagation();
    registerTap(e.currentTarget, e.clientX, e.clientY);
  }

  function onPointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    if (locked || tapPhase !== 'BR' || !firstTap) return;
    setPreviewCorner(canvasPointFromClient(e.currentTarget, e.clientX, e.clientY));
  }

  function onTouchStart(e: React.TouchEvent<HTMLCanvasElement>) {
    if (e.touches.length === 0) return;
    e.preventDefault();
    e.stopPropagation();
    const t = e.touches[0];
    registerTap(e.currentTarget, t.clientX, t.clientY);
  }

  function undoLast() {
    if (locked) return;
    if (tapPhase === 'BR' && firstTap) {
      setFirstTap(null);
      setPreviewCorner(null);
      setTapPhase('TL');
      return;
    }
    if (stepIndex > 0) {
      const prevZone = ZONE_ORDER[stepIndex - 1];
      setZones((z) => {
        const next = { ...z };
        delete next[prevZone];
        return next;
      });
      setStepIndex(stepIndex - 1);
      setTapPhase('TL');
      setFirstTap(null);
      setDiag(`Corrige ${ZONE_LABEL[prevZone]} — coin HAUT-GAUCHE`);
    } else if (zones.DEALER) {
      setZones({});
      setDiag('BANQUE — coin HAUT-GAUCHE');
    }
  }

  return (
    <div className="camera-shell">
      <h1>CAMERA</h1>
      <div style={{ textAlign: 'center' }}>
        <span className={`status-pill ${connected ? 'ok' : 'bad'}`}>
          SESSION {sessionId.toUpperCase()}
        </span>
        <span className={`status-pill ${locked ? 'ok' : 'bad'}`} style={{ marginLeft: 8 }}>
          {locked ? 'ZONES LOCK' : 'SETUP ZONES'}
        </span>
        <span className={`status-pill ${yoloReady ? 'ok' : 'bad'}`} style={{ marginLeft: 8 }}>
          {yoloReady ? 'YOLO ON' : 'YOLO…'}
        </span>
      </div>

      <div className="video-wrap">
        <video ref={videoRef} playsInline muted />
        <canvas ref={canvasRef} className="process-canvas" aria-hidden />
        <canvas
          ref={overlayRef}
          className="overlay"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={(e) => e.preventDefault()}
          onClick={(e) => {
            e.preventDefault();
            registerTap(e.currentTarget, e.clientX, e.clientY);
          }}
          onTouchStart={onTouchStart}
          onTouchMove={(e) => {
            if (locked || tapPhase !== 'BR' || !firstTap || e.touches.length === 0) return;
            e.preventDefault();
            const t = e.touches[0];
            setPreviewCorner(
              canvasPointFromClient(e.currentTarget, t.clientX, t.clientY),
            );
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
          fontSize: '0.95rem',
        }}
      >
        {stepHelp}
      </p>

      {/* Diagnostic panel */}
      <div className="diag-panel">
        <div className="diag-row">
          <span>CAMERA</span>
          <strong className={pipeDiag.camera === 'ON' ? 'ok' : 'bad'}>
            {pipeDiag.camera}
          </strong>
        </div>
        <div className="diag-row">
          <span>FRAME</span>
          <strong className={pipeDiag.frame === 'OK' ? 'ok' : 'bad'}>
            {pipeDiag.frame}
            {pipeDiag.frame !== '—' ? ` (${pipeDiag.frameMean})` : ''}
          </strong>
        </div>
        <div className="diag-row">
          <span>YOLO</span>
          <strong className={pipeDiag.yolo === 'ON' ? 'ok' : 'bad'}>
            {pipeDiag.yolo}
            {pipeDiag.inferenceMs ? ` ${pipeDiag.inferenceMs}ms` : ''}
          </strong>
        </div>
        <div className="diag-row">
          <span>DETECTIONS</span>
          <strong className={pipeDiag.detections > 0 ? 'ok' : ''}>
            {pipeDiag.detections}
          </strong>
        </div>
        <div className="diag-row">
          <span>YOLO HITS</span>
          <strong>{pipeDiag.yoloHits}</strong>
        </div>
        <div className="diag-row">
          <span>MAX SCORE</span>
          <strong>{pipeDiag.rawMaxScore.toFixed(3)}</strong>
        </div>
      </div>

      {pipeDiag.yoloError && (
        <p style={{ margin: 0, color: '#c45c5c', fontSize: '0.8rem' }}>
          YOLO err: {pipeDiag.yoloError}
        </p>
      )}

      <div className="diag-log">
        {pipeDiag.lastLog.length === 0 ? (
          <div className="diag-log-empty">Logs pipeline…</div>
        ) : (
          pipeDiag.lastLog.map((line, i) => (
            <div key={`${i}-${line.slice(0, 24)}`}>{line}</div>
          ))
        )}
      </div>

      <div className="metrics">
        <div>
          FPS
          <strong>{metrics.fps || '—'}</strong>
        </div>
        <div>
          LATENCE
          <strong>{metrics.latencyMs ? `${metrics.latencyMs} ms` : '—'}</strong>
        </div>
        <div>
          DETECTIONS
          <strong>{metrics.detections}</strong>
        </div>
        <div>
          TRACKS
          <strong>{metrics.tracks}</strong>
        </div>
      </div>

      <p style={{ margin: 0, color: 'var(--muted)', fontSize: '0.85rem' }}>{diag}</p>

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
          <button className="btn" onClick={recaptureBaseline}>
            BASELINE VIDE
          </button>
        )}
        {!locked && (
          <button className="btn" onClick={undoLast}>
            ANNULER
          </button>
        )}
        <button className="btn btn-ghost" onClick={resetZones}>
          RECALIBRER
        </button>
      </div>
    </div>
  );
}
