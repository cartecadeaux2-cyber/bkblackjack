import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams } from 'react-router-dom';
import type { GameState, ZoneId } from '@bk/shared';
import {
  MarkerDetector,
  VisionPipeline,
  ZonePresenceTracker,
  normalizeRect,
  type Point2D,
  type PresencePhase,
  type Rect,
} from '@bk/vision';
import { useSessionSocket } from '../hooks/useSessionSocket';
import { type VisionZoneKey } from '../vision/visionApi';
import { YoloZoneIdentity } from '../vision/yoloZoneIdentity';
import { prettyCardCode } from '../vision/yoloCards';
import { announceCardOnce, clearAnnouncedCards } from '../vision/announceCard';

function seatZone(seat: number): ZoneKey | null {
  if (seat === 1) return 'PLAYER_1';
  if (seat === 2) return 'PLAYER_2';
  if (seat === 3) return 'PLAYER_3';
  return null;
}

function focusZoneFromState(state: GameState | null): ZoneKey | null {
  if (!state) return null;
  if (state.phase === 'PLAYER_TURN' && state.activeSeat) {
    return seatZone(state.activeSeat);
  }
  if (state.phase === 'INITIAL_DEAL') {
    const n = state.players.length;
    const totalSlots = n + 1;
    const index = state.dealOrderIndex;
    if (index >= totalSlots * 2) return 'DEALER';
    const slot = index % totalSlots;
    if (slot < n) return seatZone(state.players[slot].seat);
    return 'DEALER';
  }
  if (state.phase === 'DEALER_TURN') return 'DEALER';
  return null;
}

/** True when deal order expects the face-down banque hole card next. */
function expectsDealerHole(state: GameState | null): boolean {
  if (!state || state.phase !== 'INITIAL_DEAL') return false;
  if (state.config.rules.holeCardMode !== 'hole_card') return false;
  const n = state.players.length;
  const totalSlots = n + 1;
  const index = state.dealOrderIndex;
  if (index >= totalSlots * 2) return false;
  const pass = Math.floor(index / totalSlots);
  const slot = index % totalSlots;
  return pass === 1 && slot === n;
}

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
  const yoloIdRef = useRef(new YoloZoneIdentity());
  const markerRef = useRef(new MarkerDetector());
  const markerCooldownRef = useRef<Record<string, number>>({});
  const markerFrameRef = useRef(0);
  const zonesRef = useRef<Partial<Record<ZoneKey, Rect>>>({});
  const phaseRef = useRef<AppPhase>('SETUP');
  const prevPresence = useRef<Partial<Record<ZoneKey, PresencePhase>>>({});
  /** UI lock: once PRESENT, never show EMPTY until tracker confirms ABSENT */
  const presenceLocked = useRef<Partial<Record<ZoneKey, boolean>>>({});
  /** After new round: zone must go ABSENT before new cards may inject */
  const awaitAbsentRef = useRef<Partial<Record<ZoneKey, boolean>>>({});
  const lastRoundRef = useRef(0);
  const gameStateRef = useRef<GameState | null>(null);
  const holeWatchRef = useRef({
    active: false,
    baseBlob: 0,
    baseScore: 0,
    upFrames: 0,
    done: false,
  });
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
  const [fps, setFps] = useState(0);
  const [yoloOk, setYoloOk] = useState(false);
  const [yoloEp, setYoloEp] = useState('');

  const {
    connected,
    state: gameState,
    emitCalibration,
    emitMetrics,
    emitDealer,
    emitCard,
    emitMarker,
  } = useSessionSocket(sessionId.toUpperCase(), 'CAMERA');

  useEffect(() => {
    gameStateRef.current = gameState;
  }, [gameState]);

  useEffect(() => {
    yoloIdRef.current.onHiddenHole = (trackingId: string) => {
      emitCard({
        zone: 'DEALER',
        status: 'HIDDEN',
        confidence: 1,
        trackingId,
      });
    };
    yoloIdRef.current.onCardConfirmed = (id, label) => {
      announceCardOnce(id, label);
    };
    return () => {
      yoloIdRef.current.onHiddenHole = null;
      yoloIdRef.current.onCardConfirmed = null;
    };
  }, [emitCard]);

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
    void yoloIdRef.current
      .load()
      .then(() => {
        setYoloOk(true);
        setYoloEp(yoloIdRef.current.ep);
        console.log(`[yolo] ready ep=${yoloIdRef.current.ep}`);
      })
      .catch((e) => {
        setYoloOk(false);
        console.error('[yolo] load failed', e);
        setDiag('YOLO modèle introuvable — /models/playing-cards.onnx');
      });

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
    yoloIdRef.current.clearAll();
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

  const resetVisualRound = useCallback(() => {
    yoloIdRef.current.clearAll();
    clearAnnouncedCards();
    markerCooldownRef.current = {};
    prevPresence.current = {};
    presenceLocked.current = {};
    presenceLogRef.current = [];
    setPresenceLog([]);
    holeWatchRef.current = {
      active: false,
      baseBlob: 0,
      baseScore: 0,
      upFrames: 0,
      done: false,
    };
    const gate: Partial<Record<ZoneKey, boolean>> = {};
    const emptyUi: Partial<Record<ZoneKey, ZoneUi>> = {};
    for (const z of ZONE_ORDER) {
      gate[z] = true;
      emptyUi[z] = { phase: 'ABSENT', label: 'EMPTY', cards: 'EMPTY' };
    }
    awaitAbsentRef.current = gate;
    setZoneUi(emptyUi);
    setDiag('● PARTIE EN COURS');
  }, []);

  // New manche from croupier (NEXT_ROUND / START_ROUND) → clear camera visuals
  useEffect(() => {
    if (!gameState) return;
    const rn = gameState.roundNumber;
    if (rn > 0 && rn !== lastRoundRef.current) {
      const prev = lastRoundRef.current;
      lastRoundRef.current = rn;
      if (prev > 0 || gameState.phase === 'INITIAL_DEAL') {
        resetVisualRound();
        if (phaseRef.current === 'READY' || phaseRef.current === 'LOCKED') {
          setAppPhase('GAME_RUNNING');
        }
      }
    }
  }, [gameState, resetVisualRound]);

  const startGame = useCallback(() => {
    if (appPhase !== 'READY' && appPhase !== 'LOCKED') return;
    resetVisualRound();
    setAppPhase('GAME_RUNNING');
    emitDealer('START_ROUND');
  }, [appPhase, emitDealer, resetVisualRound]);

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

  const onYoloCard = useCallback(
    (
      zone: ZoneKey,
      view: { phase: string; display: string; codes: string[] },
      confirmedNew: string | null,
    ) => {
      if (confirmedNew) {
        logIdentity(zone, `CONFIRMED ${prettyCardCode(confirmedNew)}`);
        setDiag(`${ZONE_LABEL[zone]} → ${prettyCardCode(confirmedNew)}`);
      } else if (view.phase === 'IDENTIFYING') {
        logIdentity(zone, 'IDENTIFYING');
      } else if (view.phase === 'UNKNOWN') {
        logIdentity(zone, 'UNKNOWN');
      }
      setZoneUi((p) => ({
        ...p,
        [zone]: {
          phase: 'PRESENT',
          label: 'CARD PRESENT',
          cards: view.display,
        },
      }));
      setIdPerf(
        `${ZONE_LABEL[zone]} ${view.phase} ${view.display} · ${yoloIdRef.current.lastInferenceMs}ms (${yoloIdRef.current.ep})`,
      );
    },
    [logIdentity],
  );

  const onLocalClear = useCallback(
    async (zone: ZoneKey) => {
      // Presence ABSENT (arm/occlusion) ≠ physical remove from blackjack.
      // Keep confirmed card instances + engine hand; only refresh UI.
      presenceLocked.current[zone] = false;
      logPresence(zone, 'EMPTY');
      const kept = yoloIdRef.current.view(zone);
      const hasCards = kept.codes.length > 0;
      setZoneUi((p) => ({
        ...p,
        [zone]: {
          phase: hasCards ? 'PRESENT' : 'ABSENT',
          label: hasCards ? 'CARD PRESENT' : 'EMPTY',
          cards: hasCards ? kept.display : 'EMPTY',
        },
      }));
    },
    [logPresence],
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
          // New round gate: already-empty zones arm immediately
          if (awaitAbsentRef.current[key] && snap.phase === 'ABSENT') {
            awaitAbsentRef.current[key] = false;
          }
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
        }

        // YOLO on PRESENT zones only — skip zones waiting for clear after new round
        const presentForYolo: Array<{ zone: ZoneKey; rect: Rect }> = [];
        for (const snap of snaps) {
          const key = snap.zone as ZoneKey;
          if (!ZONE_ORDER.includes(key)) continue;
          if (awaitAbsentRef.current[key]) continue;
          if (
            (snap.phase === 'PRESENT' || snap.phase === 'REMOVING') &&
            zmap[key]
          ) {
            presentForYolo.push({ zone: key, rect: zmap[key]! });
          }
        }
        const holeExpected = expectsDealerHole(gameStateRef.current);
        const focusZ = focusZoneFromState(gameStateRef.current);
        if (presentForYolo.length && yoloIdRef.current.ready) {
          const allCalibrated: Array<{ zone: ZoneKey; rect: Rect }> = [];
          for (const key of ZONE_ORDER) {
            if (zmap[key]) allCalibrated.push({ zone: key, rect: zmap[key]! });
          }
          yoloIdRef.current.tryInfer(
            frame,
            presentForYolo,
            sessionId,
            onYoloCard,
            allCalibrated,
            holeExpected,
            focusZ,
          );
        }

        // RED=STAND / BLUE=HIT — only active player zone, short confirm + cooldown
        markerFrameRef.current += 1;
        const gs = gameStateRef.current;
        if (
          gs?.phase === 'PLAYER_TURN' &&
          gs.activeSeat &&
          markerFrameRef.current % 2 === 0
        ) {
          const activeZ = seatZone(gs.activeSeat);
          if (activeZ && zmap[activeZ] && !awaitAbsentRef.current[activeZ]) {
            const { red, blue } = markerRef.current.detectInZones(frame, [
              { zone: activeZ, rect: zmap[activeZ]! },
            ]);
            const nowMs = Date.now();
            const tryEmit = (
              color: 'RED' | 'BLUE',
              action: 'STAND' | 'HIT',
              list: typeof red,
            ) => {
              const hit = list.find((d) => d.zone === activeZ);
              if (!hit) return;
              const key = `${activeZ}:${action}`;
              const last = markerCooldownRef.current[key] ?? 0;
              if (nowMs - last < 2200) return;
              markerCooldownRef.current[key] = nowMs;
              emitMarker({
                zone: activeZ,
                color,
                action,
                confidence: 0.9,
                trackingId: hit.id,
              });
              logPresence(activeZ, `${color} → ${action}`);
            };
            tryEmit('RED', 'STAND', red);
            tryEmit('BLUE', 'HIT', blue);
          }
        }

        // BANQUE hole face-down: presence grows vs snapshot when hole is expected
        const dealerSnap = snaps.find((s) => s.zone === 'DEALER');
        const hw = holeWatchRef.current;
        if (
          holeExpected &&
          !hw.done &&
          !yoloIdRef.current.hasDealerHiddenHole() &&
          !awaitAbsentRef.current.DEALER
        ) {
          if (!hw.active) {
            holeWatchRef.current = {
              active: true,
              baseBlob: dealerSnap?.blobFrac ?? 0,
              baseScore: dealerSnap?.score ?? 0,
              upFrames: 0,
              done: false,
            };
          } else if (dealerSnap?.present) {
            const blobUp =
              (dealerSnap.blobFrac ?? 0) >= hw.baseBlob + 0.05;
            const scoreUp = (dealerSnap.score ?? 0) >= hw.baseScore + 6;
            if (blobUp || scoreUp) hw.upFrames += 1;
            else hw.upFrames = Math.max(0, hw.upFrames - 1);
            if (hw.upFrames >= 3) {
              const view = yoloIdRef.current.markDealerHiddenHole();
              emitCard({
                zone: 'DEALER',
                status: 'HIDDEN',
                confidence: 1,
                trackingId: `BANK_HOLE_${lastRoundRef.current}`,
              });
              holeWatchRef.current.done = true;
              setZoneUi((p) => ({
                ...p,
                DEALER: {
                  phase: 'PRESENT',
                  label: 'CARD PRESENT',
                  cards: view.display,
                },
              }));
              logIdentity('DEALER', 'CONFIRMED ??');
            }
          }
        } else if (!holeExpected) {
          holeWatchRef.current.active = false;
          holeWatchRef.current.upFrames = 0;
          if (
            gameStateRef.current?.dealer.cards.some(
              (c) => 'hidden' in c && c.hidden,
            )
          ) {
            holeWatchRef.current.done = true;
          }
        }

        if (changes.length) {
          setZoneUi((p) => {
            const next = { ...p };
            for (const { key, presence } of changes) {
              const cur = next[key];
              if (presence === 'ABSENT') {
                awaitAbsentRef.current[key] = false;
                if (presenceLocked.current[key] && cur?.label === 'CARD PRESENT') {
                  continue;
                }
                next[key] = { phase: 'ABSENT', label: 'EMPTY', cards: 'EMPTY' };
              } else if (presence === 'CANDIDATE') {
                if (presenceLocked.current[key]) {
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
                const id = yoloIdRef.current.view(key);
                // Presence yes — identity only if confirmed; else IDENTIFYING / UNKNOWN
                const keep =
                  id.phase === 'CONFIRMED' || id.phase === 'STABLE'
                    ? id.display
                    : id.phase === 'UNKNOWN'
                      ? 'IDENTITY_UNKNOWN'
                      : id.phase === 'IDENTIFYING'
                        ? 'IDENTIFYING'
                        : cur?.cards &&
                            cur.cards !== 'EMPTY' &&
                            cur.cards !== '—' &&
                            cur.cards !== '…'
                          ? cur.cards
                          : 'IDENTIFYING';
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
            }
            if (
              presence === 'ABSENT' &&
              (prev === 'PRESENT' || prev === 'REMOVING')
            ) {
              awaitAbsentRef.current[key] = false;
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
    onLocalClear,
    onYoloCard,
    logPresence,
    logIdentity,
    emitCard,
    emitMarker,
    sessionId,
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
          className={`status-pill ${yoloOk ? 'ok' : 'bad'}`}
          style={{ marginLeft: 8 }}
        >
          YOLO {yoloOk ? `ON (${yoloEp || '…'})` : 'OFF'}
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
              u?.cards && u.cards !== 'EMPTY' && u.cards !== '—'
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
              resetVisualRound();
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
              yoloIdRef.current.clearAll();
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
