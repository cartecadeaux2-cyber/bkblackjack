import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import type { Rank, Suit, ZoneId } from '@bk/shared';
import {
  VisionPipeline,
  ZonePresenceTracker,
  normalizeRect,
  type Point2D,
  type Rect,
  type ZonePresenceSnapshot,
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

interface ZoneIdInfo {
  rank: Rank;
  suit: Suit;
  label: string;
  confidence: number;
}

interface StoredZones {
  zones: Partial<Record<ZoneKey, Rect>>;
  imageSize: { width: number; height: number };
}

function storageKey(sessionId: string) {
  return `bk_zones_v2_${sessionId.toUpperCase()}`;
}

export function CameraPage() {
  const { sessionId = '' } = useParams();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const cropCanvasRef = useRef<HTMLCanvasElement>(null);
  const pipelineRef = useRef<VisionPipeline | null>(null);
  const presenceRef = useRef(
    new ZonePresenceTracker({
      enterScore: 11,
      exitScore: 6,
      confirmFrames: 3,
      clearFrames: 4,
    }),
  );
  const yoloRef = useRef<YoloCardModel | null>(null);
  const yoloHitsRef = useRef<YoloCardHit[]>([]);
  const yoloBusyRef = useRef(false);
  const idsRef = useRef<Partial<Record<ZoneKey, ZoneIdInfo | null>>>({});
  const prevPresentRef = useRef<Partial<Record<ZoneKey, boolean>>>({});
  const emittedPresentRef = useRef<Set<string>>(new Set());
  const frameCountRef = useRef(0);
  const rafRef = useRef<number>(0);
  const zonesRef = useRef<Partial<Record<ZoneKey, Rect>>>({});
  const lockedRef = useRef(false);
  const testModeRef = useRef(false);
  const lastTapAt = useRef(0);

  const [running, setRunning] = useState(false);
  const [yoloReady, setYoloReady] = useState(false);
  const [locked, setLocked] = useState(false);
  const [testMode, setTestMode] = useState(false);
  const [diag, setDiag] = useState('Démarre la caméra');
  const [stepIndex, setStepIndex] = useState(0);
  const [tapPhase, setTapPhase] = useState<'TL' | 'BR'>('TL');
  const [firstTap, setFirstTap] = useState<Point2D | null>(null);
  const [zones, setZones] = useState<Partial<Record<ZoneKey, Rect>>>({});
  const [previewCorner, setPreviewCorner] = useState<Point2D | null>(null);
  const [snapshots, setSnapshots] = useState<ZonePresenceSnapshot[]>([]);
  const [ids, setIds] = useState<Partial<Record<ZoneKey, ZoneIdInfo | null>>>({});
  const [frameOk, setFrameOk] = useState(false);
  const [frameMean, setFrameMean] = useState(0);
  const [detections, setDetections] = useState(0);
  const [fps, setFps] = useState(0);

  const { connected, emitCard, emitMarker, emitMetrics, emitCalibration } = useSessionSocket(
    sessionId.toUpperCase(),
    'CAMERA',
  );

  const currentZone = ZONE_ORDER[stepIndex] as ZoneKey | undefined;
  const allZonesReady = ZONE_ORDER.every((z) => zones[z]);

  useEffect(() => {
    lockedRef.current = locked;
  }, [locked]);
  useEffect(() => {
    testModeRef.current = testMode;
  }, [testMode]);
  useEffect(() => {
    zonesRef.current = zones;
  }, [zones]);
  useEffect(() => {
    idsRef.current = ids;
  }, [ids]);

  useEffect(() => {
    pipelineRef.current = new VisionPipeline();
    const yolo = new YoloCardModel({ confThr: 0.12 });
    yoloRef.current = yolo;
    void yolo
      .load('/models/playing-cards.onnx')
      .then(() => setYoloReady(true))
      .catch((e) => console.warn('YOLO optional ID failed', e));

    // Restore persisted zones (coords only — baseline captured after lock)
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
  }, [sessionId]);

  const stepHelp = useMemo(() => {
    if (testMode) return 'TEST CARTE — pose une carte dans P1';
    if (locked) return 'Surveillance continue des 4 zones (présence image)';
    if (!currentZone) return 'Zones prêtes — table VIDE puis VERROUILLER';
    const label = ZONE_LABEL[currentZone];
    if (tapPhase === 'TL') {
      return `Étape ${stepIndex + 1}/4 — ${label} : coin HAUT-GAUCHE`;
    }
    return `Étape ${stepIndex + 1}/4 — ${label} : coin BAS-DROIT`;
  }, [locked, testMode, currentZone, tapPhase, stepIndex]);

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
        : 'Caméra OK — définis BANQUE puis P1 P2 P3',
    );
  }, [allZonesReady]);

  const applyLock = useCallback(
    (zoneMap: Partial<Record<ZoneKey, Rect>>) => {
      const pipe = pipelineRef.current;
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!pipe || !canvas) return false;
      if (!ZONE_ORDER.every((z) => zoneMap[z])) return false;

      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (ctx && video && video.videoWidth) {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      }
      const emptyFrame =
        ctx && canvas.width
          ? ctx.getImageData(0, 0, canvas.width, canvas.height)
          : null;

      const payload: Partial<Record<ZoneId, Rect>> = {
        DEALER: zoneMap.DEALER,
        PLAYER_1: zoneMap.PLAYER_1,
        PLAYER_2: zoneMap.PLAYER_2,
        PLAYER_3: zoneMap.PLAYER_3,
      };
      const cal = pipe.calibrateFromImageZones(
        payload,
        { width: canvas.width, height: canvas.height },
        emptyFrame,
      );

      const zoneList = ZONE_ORDER.map((z) => ({
        zone: z as ZoneId,
        rect: zoneMap[z]!,
      }));
      const n = emptyFrame
        ? presenceRef.current.captureBaselines(emptyFrame, zoneList)
        : 0;

      emittedPresentRef.current.clear();
      prevPresentRef.current = {};
      idsRef.current = {};
      setIds({});
      yoloHitsRef.current = [];

      setLocked(true);
      setDiag(
        n === 4
          ? 'Zones verrouillées — surveillance ON. Pose une carte.'
          : 'Zones OK mais baseline incomplète — recharge / VERROUILLER table vide',
      );

      emitCalibration({
        homography: cal.homography,
        zones: cal.zones,
        imageSize: cal.imageSize,
        manualImageZones: true,
      });

      try {
        localStorage.setItem(
          storageKey(sessionId),
          JSON.stringify({
            zones: zoneMap,
            imageSize: { width: canvas.width, height: canvas.height },
          } satisfies StoredZones),
        );
      } catch {
        /* ignore */
      }
      return n === 4;
    },
    [emitCalibration, sessionId],
  );

  const lockZones = useCallback(() => {
    if (!applyLock(zones)) {
      setDiag('Échec verrouillage — vérifie les 4 zones et la caméra');
    }
  }, [applyLock, zones]);

  const recaptureBaseline = useCallback(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !locked) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    if (video?.videoWidth) ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const zoneList = ZONE_ORDER.filter((z) => zones[z]).map((z) => ({
      zone: z as ZoneId,
      rect: zones[z]!,
    }));
    const n = presenceRef.current.captureBaselines(frame, zoneList);
    pipelineRef.current?.captureEmptyBaselines(frame);
    pipelineRef.current?.resetTracking();
    emittedPresentRef.current.clear();
    idsRef.current = {};
    setIds({});
    setDiag(
      n === 4
        ? 'Baseline vide recapturée — repose les cartes'
        : 'Baseline échouée',
    );
  }, [locked, zones]);

  const resetZones = useCallback(() => {
    pipelineRef.current?.setCalibration(null);
    pipelineRef.current?.resetTracking();
    presenceRef.current.clear();
    setZones({});
    setStepIndex(0);
    setTapPhase('TL');
    setFirstTap(null);
    setPreviewCorner(null);
    setLocked(false);
    setTestMode(false);
    setSnapshots([]);
    setIds({});
    setDiag('Recalibrage — coin HAUT-GAUCHE BANQUE');
    try {
      localStorage.removeItem(storageKey(sessionId));
    } catch {
      /* ignore */
    }
  }, [sessionId]);

  const startTestCarte = useCallback(() => {
    if (!locked) {
      setDiag('Verrouille d’abord les zones (table vide)');
      return;
    }
    setTestMode(true);
    setDiag('TEST CARTE — pose une VRAIE carte dans P1');
  }, [locked]);

  // Main vision loop
  useEffect(() => {
    if (!running) return;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const overlay = overlayRef.current!;
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    const octx = overlay.getContext('2d')!;
    let lastUi = 0;
    let lastMetricsEmit = 0;
    let lastFpsTs = performance.now();
    let frames = 0;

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

      let sampleSum = 0;
      for (let i = 0; i < 64; i++) {
        const idx = (i * 97 * 4) % (frame.data.length - 4);
        sampleSum += frame.data[idx] + frame.data[idx + 1] + frame.data[idx + 2];
      }
      const mean = sampleSum / (64 * 3);
      const alive = mean > 4;

      frames += 1;
      frameCountRef.current += 1;
      const now = performance.now();
      if (now - lastFpsTs > 1000) {
        setFps(Math.round((frames * 1000) / (now - lastFpsTs)));
        frames = 0;
        lastFpsTs = now;
      }

      const zmap = zonesRef.current;
      let snaps: ZonePresenceSnapshot[] = [];

      if (lockedRef.current && alive && presenceRef.current.hasBaselines()) {
        snaps = presenceRef.current.update(frame);

        // YOLO ID only on PRESENT zones (optional)
        const yolo = yoloRef.current;
        if (
          yolo?.ready &&
          !yoloBusyRef.current &&
          frameCountRef.current % 4 === 0
        ) {
          const presentZones = snaps
            .filter((s) => s.present || s.phase === 'CANDIDATE')
            .map((s) => ({
              zone: s.zone,
              rect: zmap[s.zone as ZoneKey]!,
            }))
            .filter((z) => z.rect);

          if (presentZones.length) {
            yoloBusyRef.current = true;
            void yolo
              .detectZones(frame, presentZones)
              .then((hits) => {
                yoloHitsRef.current = hits;
                const nextIds = { ...idsRef.current };
                for (const h of hits) {
                  if (!h.zone) continue;
                  const zk = h.zone as ZoneKey;
                  // Keep best confidence per zone
                  const prev = nextIds[zk];
                  if (!prev || h.confidence > prev.confidence) {
                    nextIds[zk] = {
                      rank: h.rank,
                      suit: h.suit,
                      label: h.label,
                      confidence: h.confidence,
                    };
                  }
                }
                idsRef.current = nextIds;
              })
              .finally(() => {
                yoloBusyRef.current = false;
              });
          } else {
            yoloHitsRef.current = [];
          }
        }

        // Transitions → engine events
        for (const s of snaps) {
          const zk = s.zone as ZoneKey;
          const was = !!prevPresentRef.current[zk];
          const is = s.present;
          if (!was && is) {
            const id = idsRef.current[zk];
            const emitKey = `${zk}:${id?.label ?? 'unk'}:${Math.floor(now / 2000)}`;
            if (!emittedPresentRef.current.has(`${zk}:PRESENT`)) {
              emittedPresentRef.current.add(`${zk}:PRESENT`);
              emitCard({
                trackingId: `presence_${zk}`,
                zone: zk,
                rank: id?.rank,
                suit: id?.suit,
                confidence: id?.confidence ?? Math.min(0.95, s.score / 100),
                status: id?.rank ? 'CONFIRMED' : 'NEEDS_CONFIRMATION',
              });
            }
            void emitKey;
          }
          if (was && !is) {
            emittedPresentRef.current.delete(`${zk}:PRESENT`);
            idsRef.current[zk] = null;
            // Clear YOLO label when removed
          }
          prevPresentRef.current[zk] = is;
        }
      }

      const pipe = pipelineRef.current;
      if (pipe && lockedRef.current) {
        pipe.processFrame(frame, {
          extraDetections: yoloHitsRef.current.map((h) => h.candidate),
          labels: yoloHitsRef.current.map((h) => ({
            bbox: h.bbox,
            rank: h.rank,
            suit: h.suit,
            confidence: h.confidence,
          })),
        });
      }

      // Draw overlay
      octx.clearRect(0, 0, w, h);
      for (const key of ZONE_ORDER) {
        const rect = zmap[key];
        if (!rect) continue;
        const snap = snaps.find((s) => s.zone === key);
        const present = !!snap?.present;
        const phase = snap?.phase ?? 'ABSENT';
        octx.strokeStyle = present
          ? '#3d9b6e'
          : phase === 'CANDIDATE'
            ? '#d4b56a'
            : ZONE_COLOR[key];
        octx.lineWidth = lockedRef.current ? 3 : 2;
        octx.strokeRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle =
          (present ? '#3d9b6e' : phase === 'CANDIDATE' ? '#d4b56a' : ZONE_COLOR[key]) +
          '33';
        octx.fillRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = present ? '#3d9b6e' : ZONE_COLOR[key];
        octx.font = 'bold 13px Outfit, sans-serif';
        octx.fillText(ZONE_LABEL[key], rect.x + 6, rect.y + 16);
        if (lockedRef.current && snap) {
          octx.font = '11px monospace';
          const id = idsRef.current[key];
          const line = present
            ? id
              ? `PRÉSENTE ${id.label} ${Math.round(id.confidence * 100)}%`
              : `PRÉSENTE ${snap.score.toFixed(0)}`
            : `${phase} ${snap.score.toFixed(0)}`;
          octx.fillText(line, rect.x + 6, rect.y + 32);
        }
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

      // P1 crop preview for TEST / debug
      const cropEl = cropCanvasRef.current;
      const p1 = zmap.PLAYER_1;
      if (cropEl && p1 && lockedRef.current) {
        const cw = 160;
        const ch = Math.round((p1.h / p1.w) * cw) || 120;
        if (cropEl.width !== cw || cropEl.height !== ch) {
          cropEl.width = cw;
          cropEl.height = ch;
        }
        const cctx = cropEl.getContext('2d');
        if (cctx) {
          cctx.drawImage(
            canvas,
            p1.x,
            p1.y,
            p1.w,
            p1.h,
            0,
            0,
            cw,
            ch,
          );
        }
      }

      if (now - lastUi > 200) {
        lastUi = now;
        const det = snaps.filter((s) => s.present).length;
        setDetections(det);
        setSnapshots(snaps);
        setIds({ ...idsRef.current });
        setFrameOk(alive);
        setFrameMean(Math.round(mean * 10) / 10);

        if (!alive) {
          setDiag('FRAME NOIR — recharge la page');
        } else if (testModeRef.current) {
          const p1s = snaps.find((s) => s.zone === 'PLAYER_1');
          const id = idsRef.current.PLAYER_1;
          if (p1s?.present) {
            setDiag(
              id
                ? `P1 CARTE: PRÉSENTE · ${id.label} · ${Math.round(id.confidence * 100)}%`
                : `P1 CARTE: PRÉSENTE · score ${p1s.score.toFixed(0)}% (ID YOLO en cours…)`,
            );
          } else {
            setDiag(
              `P1 CARTE: ABSENTE · score ${p1s?.score.toFixed(0) ?? 0} (seuil entrée 11)`,
            );
          }
        } else if (lockedRef.current) {
          const parts = snaps.map((s) => {
            const lab = ZONE_LABEL[s.zone as ZoneKey] ?? s.zone;
            const id = idsRef.current[s.zone as ZoneKey];
            if (s.present) return `${lab}:${id?.label ?? 'CARTE'}`;
            return `${lab}:—`;
          });
          setDiag(parts.join(' · '));
        }
      }

      if (Date.now() - lastMetricsEmit > 1000) {
        emitMetrics(fps, 0);
        lastMetricsEmit = Date.now();
      }
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [
    running,
    firstTap,
    previewCorner,
    currentZone,
    emitCard,
    emitMarker,
    emitMetrics,
    fps,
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
    if (t - lastTapAt.current < 280) return;
    lastTapAt.current = t;
    if (locked) return;
    if (!currentZone) {
      setDiag('4 zones prêtes — VERROUILLER (table vide)');
      return;
    }
    const p = canvasPointFromClient(el, clientX, clientY);
    if (tapPhase === 'TL') {
      setFirstTap(p);
      setPreviewCorner(p);
      setTapPhase('BR');
      setDiag(`${ZONE_LABEL[currentZone]} : coin BAS-DROIT`);
      return;
    }
    if (!firstTap) {
      setTapPhase('TL');
      return;
    }
    const rect = normalizeRect(firstTap, p);
    if (rect.w < 16 || rect.h < 16) {
      setDiag('Zone trop petite');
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
      setDiag(`${ZONE_LABEL[currentZone]} OK → ${ZONE_LABEL[next]}`);
    } else {
      setStepIndex(ZONE_ORDER.length);
      setDiag('4 zones prêtes — table VIDE puis VERROUILLER');
    }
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
          {locked ? 'ZONES LOCK' : 'SETUP'}
        </span>
        <span
          className={`status-pill ${frameOk ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          FRAME {frameOk ? 'OK' : '—'}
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

      {/* Presence board */}
      <div className="presence-board">
        {ZONE_ORDER.map((key) => {
          const snap = snapshots.find((s) => s.zone === key);
          const id = ids[key];
          const present = !!snap?.present;
          return (
            <div
              key={key}
              className={`presence-card ${present ? 'present' : 'absent'}`}
            >
              <div className="presence-title">{ZONE_LABEL[key]}</div>
              <div className="presence-state">
                {present ? 'PRÉSENTE' : snap?.phase === 'CANDIDATE' ? 'CANDIDATE' : 'ABSENTE'}
              </div>
              <div className="presence-meta">
                score {snap?.score?.toFixed(0) ?? '—'}
                {present && id ? ` · ${id.label} ${Math.round(id.confidence * 100)}%` : ''}
                {present && !id ? ' · ID…' : ''}
              </div>
            </div>
          );
        })}
      </div>

      {locked && (
        <div className="crop-preview-row">
          <div>
            <div className="crop-label">CROP P1 (réel)</div>
            <canvas ref={cropCanvasRef} className="crop-preview" />
          </div>
          <div className="diag-mini">
            <div>
              CAMERA <strong className="ok">ON</strong>
            </div>
            <div>
              FRAME{' '}
              <strong className={frameOk ? 'ok' : 'bad'}>
                {frameOk ? 'OK' : 'NOIR'} ({frameMean})
              </strong>
            </div>
            <div>
              DETECTIONS <strong>{detections}</strong>
            </div>
            <div>
              FPS <strong>{fps || '—'}</strong>
            </div>
            <div>
              YOLO ID <strong>{yoloReady ? 'ON' : '…'}</strong>
            </div>
          </div>
        </div>
      )}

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
          <>
            <button className="btn btn-primary" onClick={startTestCarte}>
              TEST CARTE
            </button>
            <button className="btn" onClick={recaptureBaseline}>
              BASELINE VIDE
            </button>
            {testMode && (
              <button className="btn" onClick={() => setTestMode(false)}>
                Quitter test
              </button>
            )}
          </>
        )}
        {!locked && (
          <button className="btn" onClick={undoLast}>
            ANNULER
          </button>
        )}
        <button className="btn btn-ghost" onClick={resetZones}>
          RECALIBRER ZONES
        </button>
      </div>
    </div>
  );
}
