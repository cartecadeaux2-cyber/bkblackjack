import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import type { ZoneId } from '@bk/shared';
import {
  VisionPipeline,
  ZonePresenceTracker,
  LocalCardRecognizer,
  IdentificationStabilizer,
  canvasRectToImageData,
  extractCardCrop,
  imageDataToHqJpegBase64,
  imageSharpness,
  normalizeRect,
  type Point2D,
  type PresencePhase,
  type Rect,
} from '@bk/vision';
import { useSessionSocket } from '../hooks/useSessionSocket';
import {
  analyzeZoneCrop,
  clearVisionZone,
  cropDiffScore,
  fetchVisionStatus,
  submitCardIdentified,
  type VisionZoneKey,
} from '../vision/visionApi';

type ZoneKey = VisionZoneKey;
/** Application state machine */
type AppPhase =
  | 'SETUP'
  | 'ZONES_DEFINED'
  | 'LOCKED'
  | 'READY'
  | 'GAME_RUNNING';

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

/** Debounce before ID burst — keep short for speed */
const STABILIZE_MS = 20;
const ID_SAMPLE_GAP_MS = 16;
const ID_SAMPLES = 2;
/** Hard cap: never stay IDENTIFYING longer than this */
const ID_TIMEOUT_MS = 750;
/** One Gemini fallback attempt max per placement (async, non-blocking) */
const ID_MAX_GEMINI = 1;

interface StoredZones {
  zones: Partial<Record<ZoneKey, Rect>>;
  imageSize: { width: number; height: number };
}

interface ZoneUi {
  phase: PresencePhase | 'EMPTY';
  label: string;
  cards: string;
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
      borderInsetFrac: 0.12,
      confirmFrames: 3,
      clearFrames: 12, // anti-flicker: stay PRESENT until long absence
    }),
  );
  const localRecRef = useRef(new LocalCardRecognizer(0.5));
  /** 1 vote enough if conf≥0.62; else need 2 agreeing frames */
  const idStabRef = useRef(new IdentificationStabilizer(1, 0.5, 0.62));
  const zonesRef = useRef<Partial<Record<ZoneKey, Rect>>>({});
  const phaseRef = useRef<AppPhase>('SETUP');
  const idRequested = useRef<Partial<Record<ZoneKey, boolean>>>({});
  /** Cache: committed identity code while CARD_PRESENT — blocks Gemini spam */
  const idCached = useRef<Partial<Record<ZoneKey, string>>>({});
  const idAttempts = useRef<Partial<Record<ZoneKey, number>>>({});
  const lastIdLuma = useRef<Partial<Record<ZoneKey, Float32Array>>>({});
  const prevPresence = useRef<Partial<Record<ZoneKey, PresencePhase>>>({});
  /** UI lock: once PRESENT, never show EMPTY until tracker confirms ABSENT */
  const presenceLocked = useRef<Partial<Record<ZoneKey, boolean>>>({});
  const debounceTimer = useRef<Partial<Record<ZoneKey, number>>>({});
  const inFlight = useRef<Partial<Record<ZoneKey, number>>>({});
  const busyZone = useRef<Partial<Record<ZoneKey, boolean>>>({});
  const identifyRef = useRef<(z: ZoneKey, reason: string) => Promise<void>>(
    async () => undefined,
  );
  const quotaRef = useRef(false);
  const rafRef = useRef(0);
  const lastTapAt = useRef(0);
  const presenceLogRef = useRef<string[]>([]);

  const [running, setRunning] = useState(false);
  const [appPhase, setAppPhase] = useState<AppPhase>('SETUP');
  const [diag, setDiag] = useState('Démarre la caméra');
  const [stepIndex, setStepIndex] = useState(0);
  const [tapPhase, setTapPhase] = useState<'TL' | 'BR'>('TL');
  const [firstTap, setFirstTap] = useState<Point2D | null>(null);
  const [zones, setZones] = useState<Partial<Record<ZoneKey, Rect>>>({});
  const [previewCorner, setPreviewCorner] = useState<Point2D | null>(null);
  const [zoneUi, setZoneUi] = useState<Partial<Record<ZoneKey, ZoneUi>>>({});
  const [presenceLog, setPresenceLog] = useState<string[]>([]);
  const [idPerf, setIdPerf] = useState<string>('');
  const [analyzing, setAnalyzing] = useState<ZoneKey | null>(null);
  const [fps, setFps] = useState(0);
  const [localVisionOk, setLocalVisionOk] = useState(true);
  const [geminiOk, setGeminiOk] = useState(false);

  const { connected, emitCalibration, emitMetrics, emitDealer } = useSessionSocket(
    sessionId.toUpperCase(),
    'CAMERA',
  );

  const currentZone = ZONE_ORDER[stepIndex] as ZoneKey | undefined;
  const allZonesReady = ZONE_ORDER.every((z) => zones[z]);
  const inGame = appPhase === 'GAME_RUNNING';
  const locked = appPhase === 'LOCKED' || appPhase === 'READY' || appPhase === 'GAME_RUNNING';

  useEffect(() => {
    phaseRef.current = appPhase;
  }, [appPhase]);
  useEffect(() => {
    zonesRef.current = zones;
  }, [zones]);

  useEffect(() => {
    pipelineRef.current = new VisionPipeline();
    setLocalVisionOk(true);
    void fetchVisionStatus()
      .then((s) => {
        const quota = Boolean(s.quotaExceeded || s.vision === 'QUOTA' || s.modelStatus === 'QUOTA');
        quotaRef.current = quota;
        const gemini =
          !quota && Boolean(s.online ?? s.ready) && Boolean(s.hasGeminiKey);
        setGeminiOk(gemini);
        if (quota) setDiag('Gemini indisponible — recognition locale active');
      })
      .catch(() => setGeminiOk(false));

    try {
      const raw = localStorage.getItem(storageKey(sessionId));
      if (raw) {
        const stored = JSON.parse(raw) as StoredZones;
        if (stored?.zones && ZONE_ORDER.every((z) => stored.zones[z])) {
          setZones(stored.zones);
          setStepIndex(ZONE_ORDER.length);
          setAppPhase('ZONES_DEFINED');
          setDiag('Zones enregistrées — caméra puis VERROUILLER (table vide)');
        }
      }
    } catch {
      /* ignore */
    }
  }, [sessionId]);

  /** Scale persisted zones to current process canvas size */
  const rescaleZonesToCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas?.width) return;
    try {
      const raw = localStorage.getItem(storageKey(sessionId));
      if (!raw) return;
      const stored = JSON.parse(raw) as StoredZones;
      if (!stored?.zones || !stored.imageSize?.width) return;
      if (!ZONE_ORDER.every((z) => stored.zones[z])) return;
      const sx = canvas.width / stored.imageSize.width;
      const sy = canvas.height / stored.imageSize.height;
      if (Math.abs(sx - 1) < 0.01 && Math.abs(sy - 1) < 0.01) return;
      const next: Partial<Record<ZoneKey, Rect>> = {};
      for (const z of ZONE_ORDER) {
        const r = stored.zones[z]!;
        next[z] = { x: r.x * sx, y: r.y * sy, w: r.w * sx, h: r.h * sy };
      }
      setZones(next);
      zonesRef.current = next;
    } catch {
      /* ignore */
    }
  }, [sessionId]);

  const help = useMemo(() => {
    if (appPhase === 'GAME_RUNNING') return '● PARTIE EN COURS — pose les cartes dans les zones';
    if (appPhase === 'READY' || appPhase === 'LOCKED') {
      return 'READY TO PLAY — table vide, puis DÉMARRER';
    }
    if (appPhase === 'ZONES_DEFINED' || allZonesReady) {
      return 'Zones OK — table VIDE → VERROUILLER';
    }
    if (!currentZone) return 'Définis les 4 zones';
    return tapPhase === 'TL'
      ? `${ZONE_LABEL[currentZone]} : coin HAUT-GAUCHE`
      : `${ZONE_LABEL[currentZone]} : coin BAS-DROIT`;
  }, [appPhase, allZonesReady, currentZone, tapPhase]);

  const startCamera = useCallback(async () => {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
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
    // After first paint at 1280, remap saved zones if needed
    requestAnimationFrame(() => rescaleZonesToCanvas());
    setDiag(
      allZonesReady
        ? 'Table VIDE → VERROUILLER'
        : 'Définis BANQUE, P1, P2, P3 (2 coins chacun)',
    );
  }, [allZonesReady, rescaleZonesToCanvas]);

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
    idCached.current = {};
    idAttempts.current = {};
    lastIdLuma.current = {};
    prevPresence.current = {};
    presenceLocked.current = {};
    {
      const emptyUi: Partial<Record<ZoneKey, ZoneUi>> = {};
      for (const z of ZONE_ORDER) {
        emptyUi[z] = { phase: 'ABSENT', label: 'EMPTY', cards: 'EMPTY' };
      }
      setZoneUi(emptyUi);
    }
    setAppPhase('READY');
    setDiag('READY TO PLAY — appuie sur DÉMARRER');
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
  }, [zones, emitCalibration, sessionId]);

  const startGame = useCallback(() => {
    if (appPhase !== 'READY' && appPhase !== 'LOCKED') return;
    idRequested.current = {};
    idCached.current = {};
    idAttempts.current = {};
    lastIdLuma.current = {};
    prevPresence.current = {};
    presenceLocked.current = {};
    presenceLogRef.current = [];
    // Mandatory: all zones EMPTY at game start (no false CARD_PRESENT)
    const emptyUi: Partial<Record<ZoneKey, ZoneUi>> = {};
    for (const z of ZONE_ORDER) {
      emptyUi[z] = { phase: 'ABSENT', label: 'EMPTY', cards: 'EMPTY' };
    }
    setZoneUi(emptyUi);
    setAnalyzing(null);
    setAppPhase('GAME_RUNNING');
    setDiag('● PARTIE EN COURS');
    emitDealer('START_ROUND');
  }, [appPhase, emitDealer]);

  const pushPresenceLog = useCallback((line: string) => {
    presenceLogRef.current = [line, ...presenceLogRef.current].slice(0, 24);
    setPresenceLog([...presenceLogRef.current]);
    console.log(line);
  }, []);

  const logPresence = useCallback(
    (zone: ZoneKey, msg: string) => {
      const stamp = new Date().toISOString().slice(11, 19);
      pushPresenceLog(`${stamp} ${ZONE_LABEL[zone]} PRESENCE ${msg}`);
    },
    [pushPresenceLog],
  );

  const logIdentity = useCallback(
    (zone: ZoneKey, msg: string) => {
      const stamp = new Date().toISOString().slice(11, 19);
      pushPresenceLog(`${stamp} ${ZONE_LABEL[zone]} IDENTITY ${msg}`);
    },
    [pushPresenceLog],
  );

  const commitIdentity = useCallback(
    async (
      zone: ZoneKey,
      code: string,
      conf: number,
      alreadyInjected: boolean,
      source: 'local' | 'gemini',
    ) => {
      const pretty = code
        .replace(/S$/, '♠')
        .replace(/H$/, '♥')
        .replace(/D$/, '♦')
        .replace(/C$/, '♣');
      idCached.current[zone] = code;
      idRequested.current[zone] = true;
      logIdentity(zone, `CONFIRMED = ${code} [${source}]`);
      setZoneUi((p) => ({
        ...p,
        [zone]: {
          phase: 'PRESENT',
          label: 'CARD PRESENT',
          cards: pretty,
        },
      }));
      setDiag(`${ZONE_LABEL[zone]} → ${pretty}`);

      if (alreadyInjected) return;
      const m = code.match(/^(10|[A2-9JQK])([SHDC])$/);
      if (!m) return;
      const suitMap = {
        S: 'SPADES',
        H: 'HEARTS',
        D: 'DIAMONDS',
        C: 'CLUBS',
      } as const;
      try {
        await submitCardIdentified(
          sessionId.toUpperCase(),
          zone,
          { rank: m[1], suit: suitMap[m[2] as keyof typeof suitMap] },
          conf,
          source === 'gemini' ? 'GEMINI' : 'VISION',
        );
      } catch {
        /* non-blocking */
      }
    },
    [sessionId, logIdentity],
  );

  const identifyZone = useCallback(
    async (zone: ZoneKey, reason: string) => {
      if (phaseRef.current !== 'GAME_RUNNING') return;
      const canvas = canvasRef.current;
      const rect = zonesRef.current[zone];
      if (!canvas || !rect) return;
      if (busyZone.current[zone]) return;

      if (idCached.current[zone] && reason !== 'force') {
        logIdentity(zone, `CACHE HIT ${idCached.current[zone]}`);
        return;
      }

      const seq = Date.now();
      const t0 = performance.now();
      busyZone.current[zone] = true;
      inFlight.current[zone] = seq;
      idRequested.current[zone] = true;
      idStabRef.current.reset(zone);

      setAnalyzing(zone);
      logIdentity(zone, `IDENTIFY START (${reason})`);
      setZoneUi((p) => ({
        ...p,
        [zone]: {
          phase: 'PRESENT',
          label: 'CARD PRESENT',
          cards: 'IDENTIFYING',
        },
      }));

      const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

      // Hard timeout → leave IDENTIFYING immediately
      const timeoutId = window.setTimeout(() => {
        if (inFlight.current[zone] !== seq) return;
        if (idCached.current[zone]) return;
        logIdentity(zone, `TIMEOUT ${ID_TIMEOUT_MS}ms → UNKNOWN`);
        setZoneUi((p) => ({
          ...p,
          [zone]: {
            phase: 'PRESENT',
            label: 'CARD PRESENT',
            cards: 'IDENTITY_UNKNOWN',
          },
        }));
        setAnalyzing((a) => (a === zone ? null : a));
        setIdPerf(
          `${ZONE_LABEL[zone]} TIMEOUT ${ID_TIMEOUT_MS}ms → UNKNOWN (presence kept)`,
        );
      }, ID_TIMEOUT_MS);

      try {
        let committedCode: string | null = null;
        let committedConf = 0;
        let bestCardImg: ImageData | null = null;
        let bestSharp = -1;
        let cropMs = 0;
        let localMs = 0;

        // ——— LOCAL ONLY (sync-ish, <~100ms) ———
        for (let sample = 0; sample < ID_SAMPLES; sample++) {
          if (inFlight.current[zone] !== seq) return;
          if (performance.now() - t0 > ID_TIMEOUT_MS) break;

          const tc = performance.now();
          const zoneImg = canvasRectToImageData(canvas, rect);
          // Fast card ROI for local corner classifier
          const crop = extractCardCrop(zoneImg, { fast: true });
          cropMs += performance.now() - tc;
          const cardImg = crop.image;
          const sharp = imageSharpness(cardImg);
          if (sample === 0 || sharp > bestSharp) {
            bestSharp = sharp;
            bestCardImg = cardImg;
          }

          const tl = performance.now();
          const local = localRecRef.current.recognize(cardImg);
          localMs += performance.now() - tl;

          if (local.status === 'identified' && local.code) {
            logIdentity(
              zone,
              `LOCAL ${local.code} conf=${local.confidence.toFixed(2)}`,
            );
            const stab = idStabRef.current.push(zone, local, sharp);
            if (stab.committed && stab.code) {
              committedCode = stab.code;
              committedConf = stab.confidence;
              break;
            }
          }
          if (sample < ID_SAMPLES - 1) await sleep(ID_SAMPLE_GAP_MS);
        }

        if (!committedCode) {
          const fin = idStabRef.current.finalize(zone);
          if (fin.committed && fin.code) {
            committedCode = fin.code;
            committedConf = fin.confidence;
          }
        }

        const { luma } = cropDiffScore(canvas, rect, null);
        lastIdLuma.current[zone] = luma;

        if (committedCode) {
          window.clearTimeout(timeoutId);
          const total = Math.round(performance.now() - t0);
          setIdPerf(
            `${ZONE_LABEL[zone]} CROP ${Math.round(cropMs)}ms · LOCAL ${Math.round(localMs)}ms · ${committedCode} · TOTAL ${total}ms`,
          );
          await commitIdentity(zone, committedCode, committedConf, false, 'local');
          return;
        }

        // Local failed — leave IDENTIFYING NOW (prefer UNKNOWN over long wait)
        window.clearTimeout(timeoutId);
        const localTotal = Math.round(performance.now() - t0);
        logIdentity(zone, 'LOCAL UNKNOWN');
        setZoneUi((p) => ({
          ...p,
          [zone]: {
            phase: 'PRESENT',
            label: 'CARD PRESENT',
            cards: 'IDENTITY_UNKNOWN',
          },
        }));
        setAnalyzing((a) => (a === zone ? null : a));
        setDiag(`${ZONE_LABEL[zone]} CARD PRESENT · IDENTITY UNKNOWN`);

        // ——— GEMINI FALLBACK (async, non-blocking) — 1 shot ———
        const geminiAttempt = idAttempts.current[zone] ?? 0;
        if (
          bestCardImg &&
          !quotaRef.current &&
          geminiOk &&
          geminiAttempt < ID_MAX_GEMINI &&
          presenceLocked.current[zone] &&
          !idCached.current[zone]
        ) {
          idAttempts.current[zone] = geminiAttempt + 1;
          const cardForGemini = bestCardImg;
          const tg0 = performance.now();
          logIdentity(zone, 'GEMINI FALLBACK (async)');
          setIdPerf(
            `${ZONE_LABEL[zone]} LOCAL UNKNOWN ${localTotal}ms → GEMINI async…`,
          );

          // Fire-and-forget — does NOT hold busyZone / IDENTIFYING
          void (async () => {
            try {
              const b64 = imageDataToHqJpegBase64(cardForGemini, 0.92, 400);
              if (!b64) return;
              const out = await analyzeZoneCrop(
                sessionId.toUpperCase(),
                zone,
                b64,
                'image/jpeg',
              );
              const geminiMs = Math.round(performance.now() - tg0);
              if (idCached.current[zone] || !presenceLocked.current[zone]) return;
              if (out.skipped) {
                logIdentity(zone, `GEMINI SKIPPED ${out.reason || 'cooldown'}`);
                setIdPerf(
                  `${ZONE_LABEL[zone]} LOCAL UNKNOWN · GEMINI skipped · TOTAL ${localTotal}ms`,
                );
                return;
              }
              const c0 = out.result.cards[0];
              const conf = c0?.confidence || out.result.confidence || 0;
              if (c0?.code && conf >= 0.55) {
                logIdentity(zone, `GEMINI RESULT = ${c0.code}`);
                setIdPerf(
                  `${ZONE_LABEL[zone]} LOCAL UNKNOWN · GEMINI ${geminiMs}ms · ${c0.code} · TOTAL ${localTotal + geminiMs}ms`,
                );
                await commitIdentity(
                  zone,
                  c0.code,
                  conf,
                  Boolean(out.injectResults?.some((i) => i.ok)),
                  'gemini',
                );
              } else {
                logIdentity(zone, `GEMINI ${out.result.status.toUpperCase()}`);
                setIdPerf(
                  `${ZONE_LABEL[zone]} LOCAL UNKNOWN · GEMINI ${geminiMs}ms no-card · TOTAL ${localTotal + geminiMs}ms`,
                );
              }
            } catch (e) {
              const msg = String((e as Error).message || e);
              if (/429|QUOTA/i.test(msg)) {
                quotaRef.current = true;
                setGeminiOk(false);
                logIdentity(zone, 'GEMINI = 429');
              } else if (/503/i.test(msg)) {
                logIdentity(zone, 'GEMINI = 503');
              } else {
                logIdentity(zone, `GEMINI ERR ${msg.slice(0, 60)}`);
              }
              setIdPerf(
                `${ZONE_LABEL[zone]} LOCAL UNKNOWN · GEMINI fail · presence kept`,
              );
            }
          })();
        } else {
          setIdPerf(
            `${ZONE_LABEL[zone]} CROP ${Math.round(cropMs)}ms · LOCAL ${Math.round(localMs)}ms · UNKNOWN · TOTAL ${localTotal}ms`,
          );
        }
      } finally {
        window.clearTimeout(timeoutId);
        if (inFlight.current[zone] === seq) {
          inFlight.current[zone] = 0;
          busyZone.current[zone] = false;
          setAnalyzing((a) => (a === zone ? null : a));
        }
      }
    },
    [sessionId, geminiOk, logIdentity, commitIdentity],
  );

  useEffect(() => {
    identifyRef.current = identifyZone;
  }, [identifyZone]);

  const scheduleIdentify = useCallback(
    (zone: ZoneKey, reason: string) => {
      if (phaseRef.current !== 'GAME_RUNNING') return;
      if (idRequested.current[zone] && reason !== 'retry') return;
      const prev = debounceTimer.current[zone];
      if (prev) window.clearTimeout(prev);
      debounceTimer.current[zone] = window.setTimeout(() => {
        void identifyZone(zone, reason);
      }, STABILIZE_MS);
    },
    [identifyZone],
  );

  const onLocalClear = useCallback(
    async (zone: ZoneKey) => {
      // Only called after tracker confirmed ABSENT
      presenceLocked.current[zone] = false;
      idRequested.current[zone] = false;
      idCached.current[zone] = undefined;
      idAttempts.current[zone] = 0;
      lastIdLuma.current[zone] = undefined;
      busyZone.current[zone] = false;
      const t = debounceTimer.current[zone];
      if (t) window.clearTimeout(t);
      idStabRef.current.clearCommitted(zone);
      logPresence(zone, 'EMPTY');
      setZoneUi((p) => ({
        ...p,
        [zone]: { phase: 'ABSENT', label: 'EMPTY', cards: 'EMPTY' },
      }));
      if (phaseRef.current === 'GAME_RUNNING') {
        try {
          await clearVisionZone(sessionId.toUpperCase(), zone);
        } catch {
          /* ignore */
        }
      }
    },
    [sessionId, logPresence],
  );

  // Camera loop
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

      const phase = phaseRef.current;
      const isLocked =
        phase === 'LOCKED' || phase === 'READY' || phase === 'GAME_RUNNING';

      // Always HQ process canvas so zone coords stay valid end-to-end
      const longSide = 1280;
      const landscape = video.videoWidth >= video.videoHeight;
      const w = landscape
        ? Math.min(longSide, video.videoWidth || longSide)
        : Math.round(
            ((video.videoWidth || 720) / (video.videoHeight || 1280)) * longSide,
          );
      const h = landscape
        ? Math.round(
            ((video.videoHeight || 720) / (video.videoWidth || 1280)) * longSide,
          )
        : Math.min(longSide, video.videoHeight || longSide);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        overlay.width = w;
        overlay.height = h;
      }

      ctx.drawImage(video, 0, 0, w, h);

      frames++;
      const now = performance.now();
      if (now - fpsTs > 1000) {
        setFps(Math.round((frames * 1000) / (now - fpsTs)));
        frames = 0;
        fpsTs = now;
      }

      const zmap = zonesRef.current;

      // Presence only in GAME_RUNNING — READY stays EMPTY until a real card
      if (phase === 'GAME_RUNNING' && presenceRef.current.hasBaselines()) {
        const frame = ctx.getImageData(0, 0, w, h);
        const snaps = presenceRef.current.update(frame);
        const changes: Array<{
          key: ZoneKey;
          presence: PresencePhase;
          prev?: PresencePhase;
          score: number;
        }> = [];

        for (const snap of snaps) {
          const key = snap.zone as ZoneKey;
          if (!ZONE_ORDER.includes(key)) continue;
          const prev = prevPresence.current[key];
          if (prev !== snap.phase) {
            prevPresence.current[key] = snap.phase;
            changes.push({
              key,
              presence: snap.phase,
              prev,
              score: snap.score,
            });
          }
          // NOTE: no cropDiff reid while PRESENT — that caused IDENTIFYING flicker.
          // Identity retries are handled only by the ID worker.
        }

        if (changes.length) {
          setZoneUi((p) => {
            const next = { ...p };
            for (const { key, presence } of changes) {
              const cur = next[key];
              if (presence === 'ABSENT') {
                // UI shield: ignore ABSENT if still locked (tracker glitch)
                if (presenceLocked.current[key] && cur?.label === 'CARD PRESENT') {
                  // Wait — only clear via onLocalClear after we unlock below
                  continue;
                }
                next[key] = { phase: 'ABSENT', label: 'EMPTY', cards: 'EMPTY' };
              } else if (presence === 'CANDIDATE') {
                if (presenceLocked.current[key]) {
                  // Stay CARD PRESENT visually while locked
                  next[key] = {
                    phase: 'PRESENT',
                    label: 'CARD PRESENT',
                    cards: cur?.cards && cur.cards !== 'EMPTY' ? cur.cards : '…',
                  };
                } else {
                  next[key] = {
                    phase: 'CANDIDATE',
                    label: 'CARD_CANDIDATE',
                    cards: '…',
                  };
                }
              } else if (presence === 'PRESENT' || presence === 'REMOVING') {
                presenceLocked.current[key] = true;
                const keep =
                  cur?.cards &&
                  cur.cards !== 'EMPTY' &&
                  cur.cards !== '—'
                    ? cur.cards
                    : '…';
                next[key] = {
                  phase: 'PRESENT',
                  label: 'CARD PRESENT',
                  cards: keep,
                };
              }
            }
            return next;
          });

          for (const { key, presence, prev } of changes) {
            if (presence === 'CANDIDATE' && prev === 'ABSENT') {
              logPresence(key, 'CANDIDATE');
            }
            if (
              (presence === 'PRESENT' || presence === 'REMOVING') &&
              prev !== 'PRESENT' &&
              prev !== 'REMOVING'
            ) {
              presenceLocked.current[key] = true;
              logPresence(key, 'CARD_PRESENT');
              if (!idRequested.current[key]) scheduleIdentify(key, 'present');
            }
            // Firm ABSENT only — unlock then clear (identity never triggers this)
            if (
              presence === 'ABSENT' &&
              (prev === 'PRESENT' || prev === 'REMOVING')
            ) {
              presenceLocked.current[key] = false;
              void onLocalClear(key);
            }
          }
        }
      }

      octx.clearRect(0, 0, w, h);
      for (const key of ZONE_ORDER) {
        const rect = zmap[key];
        if (!rect) continue;
        octx.strokeStyle = ZONE_COLOR[key];
        octx.lineWidth = isLocked ? 3 : 2;
        octx.strokeRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = ZONE_COLOR[key] + '33';
        octx.fillRect(rect.x, rect.y, rect.w, rect.h);
        octx.fillStyle = ZONE_COLOR[key];
        octx.font = 'bold 14px Outfit, sans-serif';
        octx.fillText(ZONE_LABEL[key], rect.x + 6, rect.y + 18);
      }

      if (firstTap && !isLocked && previewCorner) {
        const r = normalizeRect(firstTap, previewCorner);
        octx.strokeStyle = '#fff';
        octx.setLineDash([6, 4]);
        octx.strokeRect(r.x, r.y, r.w, r.h);
        octx.setLineDash([]);
      }

      if (now - lastUi > 400) {
        lastUi = now;
        emitMetrics(fps, 0);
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
    logPresence,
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
    setZones((prev) => {
      const next = { ...prev, [currentZone]: rect };
      if (ZONE_ORDER.every((z) => next[z])) setAppPhase('ZONES_DEFINED');
      return next;
    });
    setFirstTap(null);
    setPreviewCorner(null);
    setTapPhase('TL');
    if (stepIndex < ZONE_ORDER.length - 1) setStepIndex((i) => i + 1);
    else setStepIndex(ZONE_ORDER.length);
  }

  return (
    <div className="camera-shell">
      <h1>
        {inGame ? 'PARTIE EN COURS' : 'CAMERA'}
      </h1>
      <div style={{ textAlign: 'center' }}>
        <span className={`status-pill ${connected ? 'ok' : 'bad'}`}>
          {sessionId.toUpperCase()}
        </span>
        <span
          className={`status-pill ${inGame ? 'ok' : locked ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          {appPhase}
        </span>
        {running && (
          <span className="status-pill" style={{ marginLeft: 8 }}>
            {fps} FPS
          </span>
        )}
        <span
          className={`status-pill ${localVisionOk ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          LOCAL {localVisionOk ? 'ONLINE' : 'OFF'}
        </span>
        <span
          className={`status-pill ${geminiOk ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          GEMINI {geminiOk ? 'OK' : 'UNAVAILABLE'}
        </span>
      </div>

      <div className="video-wrap">
        <video ref={videoRef} playsInline muted />
        <canvas ref={canvasRef} className="process-canvas" aria-hidden />
        <canvas
          ref={overlayRef}
          className="overlay"
          onPointerDown={(e) => {
            if (locked) return;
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
            if (locked || !e.touches[0]) return;
            e.preventDefault();
            registerTap(e.currentTarget, e.touches[0].clientX, e.touches[0].clientY);
          }}
          style={{
            touchAction: 'none',
            pointerEvents: locked ? 'none' : 'auto',
            cursor: locked ? 'default' : 'crosshair',
          }}
        />
      </div>

      <p
        style={{
          margin: 0,
          padding: '0.65rem 0.75rem',
          borderRadius: 10,
          background: inGame
            ? 'rgba(61,155,110,0.25)'
            : locked
              ? 'rgba(61,155,110,0.15)'
              : 'rgba(212,181,106,0.15)',
          border: `1px solid ${inGame || locked ? 'var(--ok)' : 'var(--gold)'}`,
          fontWeight: 600,
        }}
      >
        {help}
      </p>

      <div className="presence-board">
        {ZONE_ORDER.map((key) => {
          const u = zoneUi[key];
          const present =
            !!u &&
            (u.label === 'CARD PRESENT' ||
              u.phase === 'PRESENT' ||
              u.phase === 'REMOVING' ||
              u.phase === 'CANDIDATE');
          const identity =
            analyzing === key
              ? 'IDENTIFYING'
              : u?.cards && u.cards !== 'EMPTY' && u.cards !== '—'
                ? u.cards
                : present
                  ? '…'
                  : '—';
          return (
            <div
              key={key}
              className={`presence-card ${present ? 'present' : 'absent'}`}
            >
              <div className="presence-title">{ZONE_LABEL[key]}</div>
              <div className="presence-state">
                {present ? 'CARD PRESENT' : 'EMPTY'}
              </div>
              <div className="presence-meta">{identity}</div>
            </div>
          );
        })}
      </div>

      {inGame && idPerf && (
        <p
          style={{
            margin: 0,
            padding: '0.45rem 0.65rem',
            fontSize: '0.78rem',
            fontFamily: 'ui-monospace, Consolas, monospace',
            background: 'rgba(61,155,110,0.18)',
            borderRadius: 8,
            color: '#d8efe3',
          }}
        >
          {idPerf}
        </p>
      )}

      {inGame && presenceLog.length > 0 && (
        <pre
          style={{
            margin: 0,
            padding: '0.5rem 0.65rem',
            fontSize: '0.72rem',
            lineHeight: 1.35,
            maxHeight: 140,
            overflow: 'auto',
            background: 'rgba(0,0,0,0.35)',
            borderRadius: 8,
            color: '#c8d0d8',
          }}
        >
          {presenceLog.slice(0, 12).join('\n')}
        </pre>
      )}

      {!inGame && <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--muted)' }}>{diag}</p>}
      {inGame && diag && diag !== '● PARTIE EN COURS' && (
        <p style={{ margin: 0, fontSize: '0.85rem' }}>{diag}</p>
      )}

      <div className="actions">
        {!running && (
          <button className="btn btn-primary" onClick={() => void startCamera()}>
            Démarrer caméra
          </button>
        )}
        {running && (appPhase === 'SETUP' || appPhase === 'ZONES_DEFINED') && allZonesReady && (
          <button className="btn btn-primary" onClick={lockZones}>
            VERROUILLER
          </button>
        )}
        {running && (appPhase === 'READY' || appPhase === 'LOCKED') && (
          <button className="btn btn-primary" onClick={startGame}>
            DÉMARRER
          </button>
        )}
        {inGame && (
          <button
            className="btn"
            onClick={() => {
              idRequested.current = {};
              idCached.current = {};
              idAttempts.current = {};
              lastIdLuma.current = {};
              prevPresence.current = {};
              presenceLocked.current = {};
              presenceLogRef.current = [];
              setPresenceLog([]);
              setZoneUi({});
              setAppPhase('READY');
              setDiag('READY — manche suivante (zones conservées)');
              emitDealer('NEXT_ROUND');
            }}
          >
            FIN DE MANCHE
          </button>
        )}
        {!inGame && locked && (
          <button
            className="btn btn-ghost"
            onClick={() => {
              setAppPhase(allZonesReady ? 'ZONES_DEFINED' : 'SETUP');
              presenceRef.current.clear();
              idRequested.current = {};
              setDiag('Zones conservées — VERROUILLER à nouveau (table vide)');
            }}
          >
            Retour config
          </button>
        )}
        {!inGame && !locked && (
          <button
            className="btn btn-ghost"
            onClick={() => {
              setZones({});
              setStepIndex(0);
              setAppPhase('SETUP');
              presenceRef.current.clear();
              try {
                localStorage.removeItem(storageKey(sessionId));
              } catch {
                /* ignore */
              }
            }}
          >
            Effacer zones
          </button>
        )}
      </div>
    </div>
  );
}
