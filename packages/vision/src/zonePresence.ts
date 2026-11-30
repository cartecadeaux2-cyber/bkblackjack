import type { ZoneId } from '@bk/shared';
import type { Rect } from './types.js';

export type PresencePhase =
  | 'ABSENT'
  | 'CANDIDATE'
  | 'PRESENT'
  | 'REMOVING';

export interface ZonePresenceSnapshot {
  zone: ZoneId;
  phase: PresencePhase;
  /** Confirmed present (phase === PRESENT) */
  present: boolean;
  /** Combined presence score 0..100 */
  score: number;
  meanDiff: number;
  edgeRatio: number;
  /** Fraction of inner ROI that looks like a card blob 0..1 */
  blobFrac: number;
  /** Bounding-box aspect (w/h) of the blob, or 0 */
  blobAspect: number;
  confirmProgress: number;
  framesInPhase: number;
}

interface ZoneRuntime {
  zone: ZoneId;
  /** Full drawn zone (for reference) */
  outer: Rect;
  /** Inset ROI used for detection — excludes overlay borders */
  inner: Rect;
  /** Baseline luma on grid (inner only) */
  baseLuma: Float32Array;
  gw: number;
  gh: number;
  baseMean: number;
  phase: PresencePhase;
  framesInPhase: number;
  /** Consecutive strong-empty frames while PRESENT / REMOVING */
  missStreak: number;
  lastScore: number;
  lastMeanDiff: number;
  lastBlobFrac: number;
  lastBlobAspect: number;
}

export interface PresenceConfig {
  /** Inset as fraction of min(w,h) — keeps overlay stroke out of analysis */
  borderInsetFrac: number;
  /** Min absolute inset in pixels */
  borderInsetMinPx: number;
  /** Grid cells across the inner ROI (long side) */
  gridLong: number;
  /** Pixel |Δluma| above this → "changed" */
  changeLuma: number;
  /** MAD of changed region must exceed this */
  minMad: number;
  /** Changed cells as fraction of grid — card-like band */
  minBlobFrac: number;
  maxBlobFrac: number;
  /** Bounding box of blob as fraction of inner area */
  minBBoxFrac: number;
  maxBBoxFrac: number;
  /** Aspect w/h of blob bbox (playing cards ~0.65–0.75; allow rotation) */
  minAspect: number;
  maxAspect: number;
  /** Fill: changed cells / bbox cells */
  minFill: number;
  /** Consecutive occupied frames → PRESENT (fast appear) */
  confirmFrames: number;
  /**
   * Consecutive STRONG-empty frames required to leave PRESENT.
   * High on purpose — anti-flicker while a real card sits still.
   */
  clearFrames: number;
}

const DEFAULTS: PresenceConfig = {
  borderInsetFrac: 0.12,
  borderInsetMinPx: 8,
  gridLong: 32,
  changeLuma: 22,
  minMad: 14,
  minBlobFrac: 0.08,
  maxBlobFrac: 0.75,
  minBBoxFrac: 0.09,
  maxBBoxFrac: 0.88,
  minAspect: 0.38,
  maxAspect: 2.6,
  minFill: 0.28,
  confirmFrames: 3,
  // ~350–500ms of continuous absence at 30fps before EMPTY
  clearFrames: 12,
};

/**
 * Card PRESENCE only — never rank/suit.
 * Uses INNER ROI (excludes zone border) + blob geometry vs empty baseline.
 * PIXEL CHANGE alone is NOT enough for CARD_PRESENT.
 */
export class ZonePresenceTracker {
  private zones = new Map<ZoneId, ZoneRuntime>();
  private cfg: PresenceConfig;
  private lastSnapshots: ZonePresenceSnapshot[] = [];

  constructor(cfg: Partial<PresenceConfig> = {}) {
    this.cfg = { ...DEFAULTS, ...cfg };
  }

  clear(): void {
    this.zones.clear();
    this.lastSnapshots = [];
  }

  hasBaselines(): boolean {
    return this.zones.size > 0;
  }

  getSnapshots(): ZonePresenceSnapshot[] {
    return this.lastSnapshots;
  }

  /**
   * Capture empty-table baselines. Zones must be EMPTY.
   */
  captureBaselines(
    frame: ImageData,
    zoneRects: Array<{ zone: ZoneId; rect: Rect }>,
  ): number {
    this.zones.clear();
    for (const { zone, rect } of zoneRects) {
      const outer = clampRect(rect, frame.width, frame.height);
      const inner = insetRect(
        outer,
        this.cfg.borderInsetFrac,
        this.cfg.borderInsetMinPx,
        frame.width,
        frame.height,
      );
      if (inner.w < 16 || inner.h < 16) continue;
      const grid = sampleLumaGrid(frame, inner, this.cfg.gridLong);
      this.zones.set(zone, {
        zone,
        outer: { ...outer },
        inner: { ...inner },
        baseLuma: grid.luma,
        gw: grid.gw,
        gh: grid.gh,
        baseMean: grid.mean,
        phase: 'ABSENT',
        framesInPhase: 0,
        missStreak: 0,
        lastScore: 0,
        lastMeanDiff: 0,
        lastBlobFrac: 0,
        lastBlobAspect: 0,
      });
    }
    return this.zones.size;
  }

  /**
   * Update all zones from the current frame. Call every RAF tick when locked.
   */
  update(frame: ImageData): ZonePresenceSnapshot[] {
    const out: ZonePresenceSnapshot[] = [];
    for (const rt of this.zones.values()) {
      const inner = clampRect(rt.inner, frame.width, frame.height);
      const grid = sampleLumaGrid(frame, inner, this.cfg.gridLong, rt.gw, rt.gh);
      const analysis = analyzeCardBlob(
        rt.baseLuma,
        grid.luma,
        rt.gw,
        rt.gh,
        this.cfg,
      );

      const meanDiff = Math.abs(grid.mean - rt.baseMean);
      rt.lastScore = analysis.score;
      rt.lastMeanDiff = meanDiff;
      rt.lastBlobFrac = analysis.blobFrac;
      rt.lastBlobAspect = analysis.aspect;

      const occupied = analysis.isCardLike;
      const lockedPresent = rt.phase === 'PRESENT' || rt.phase === 'REMOVING';
      /**
       * LOCKED PRESENCE RULE (anti-flicker):
       * Once CARD_PRESENT, do NOT use isCardLike to decide emptiness.
       * Only a return toward the EMPTY baseline counts as "empty".
       * Any significant diff from baseline = card still there.
       */
      const looksLikeEmptyBaseline =
        analysis.mad < this.cfg.minMad * 0.5 && analysis.blobFrac < 0.06;
      const empty = lockedPresent
        ? looksLikeEmptyBaseline
        : !analysis.isCardLike && analysis.blobFrac < this.cfg.minBlobFrac * 0.5;

      this.advance(rt, occupied, empty);

      // Slow baseline adapt only while firmly ABSENT
      if (rt.phase === 'ABSENT' && rt.framesInPhase > 60 && empty) {
        blendLuma(rt.baseLuma, grid.luma, 0.015);
        rt.baseMean = rt.baseMean * 0.985 + grid.mean * 0.015;
      }

      const confirmNeeded =
        rt.phase === 'CANDIDATE'
          ? this.cfg.confirmFrames
          : rt.phase === 'REMOVING'
            ? this.cfg.clearFrames
            : 1;

      out.push({
        zone: rt.zone,
        phase: rt.phase,
        // REMOVING still counts as present for consumers (card not gone yet)
        present: rt.phase === 'PRESENT' || rt.phase === 'REMOVING',
        score: Math.round(analysis.score * 10) / 10,
        meanDiff: Math.round(meanDiff * 10) / 10,
        edgeRatio: 1,
        blobFrac: Math.round(analysis.blobFrac * 1000) / 1000,
        blobAspect: Math.round(analysis.aspect * 100) / 100,
        confirmProgress: Math.min(1, rt.framesInPhase / confirmNeeded),
        framesInPhase: rt.framesInPhase,
      });
    }
    this.lastSnapshots = out;
    return out;
  }

  private advance(rt: ZoneRuntime, occupied: boolean, empty: boolean): void {
    switch (rt.phase) {
      case 'ABSENT':
        rt.missStreak = 0;
        if (occupied) {
          rt.phase = 'CANDIDATE';
          rt.framesInPhase = 1;
        } else {
          rt.framesInPhase += 1;
        }
        break;
      case 'CANDIDATE':
        if (occupied) {
          rt.framesInPhase += 1;
          if (rt.framesInPhase >= this.cfg.confirmFrames) {
            rt.phase = 'PRESENT';
            rt.framesInPhase = 0;
            rt.missStreak = 0;
          }
        } else {
          // Lose candidate quickly — card not confirmed yet
          rt.phase = 'ABSENT';
          rt.framesInPhase = 0;
          rt.missStreak = 0;
        }
        break;
      case 'PRESENT':
        // LOCKED: stay PRESENT unless zone looks like empty baseline for clearFrames
        if (empty) {
          rt.missStreak += 1;
          if (rt.missStreak >= this.cfg.clearFrames) {
            rt.phase = 'REMOVING';
            rt.framesInPhase = 1;
          }
        } else {
          // Diff from baseline → card still there (even if isCardLike flickered)
          rt.missStreak = 0;
          rt.framesInPhase += 1;
        }
        break;
      case 'REMOVING':
        if (empty) {
          rt.framesInPhase += 1;
          // Second confirmation streak before ABSENT
          if (rt.framesInPhase >= this.cfg.clearFrames) {
            rt.phase = 'ABSENT';
            rt.framesInPhase = 0;
            rt.missStreak = 0;
          }
        } else {
          // Anything not baseline-empty → card still present
          rt.phase = 'PRESENT';
          rt.missStreak = 0;
          rt.framesInPhase = 0;
        }
        break;
    }
  }
}

function insetRect(
  r: Rect,
  frac: number,
  minPx: number,
  fw: number,
  fh: number,
): Rect {
  const inset = Math.max(minPx, Math.round(Math.min(r.w, r.h) * frac));
  return clampRect(
    {
      x: r.x + inset,
      y: r.y + inset,
      w: r.w - inset * 2,
      h: r.h - inset * 2,
    },
    fw,
    fh,
  );
}

function clampRect(r: Rect, w: number, h: number): Rect {
  const x = Math.max(0, Math.floor(r.x));
  const y = Math.max(0, Math.floor(r.y));
  const x2 = Math.min(w, Math.ceil(r.x + r.w));
  const y2 = Math.min(h, Math.ceil(r.y + r.h));
  return { x, y, w: Math.max(0, x2 - x), h: Math.max(0, y2 - y) };
}

function sampleLumaGrid(
  frame: ImageData,
  roi: Rect,
  gridLong: number,
  fixedGw?: number,
  fixedGh?: number,
): { luma: Float32Array; gw: number; gh: number; mean: number } {
  const long = Math.max(roi.w, roi.h);
  const short = Math.min(roi.w, roi.h);
  let gw: number;
  let gh: number;
  if (fixedGw && fixedGh) {
    gw = fixedGw;
    gh = fixedGh;
  } else if (roi.w >= roi.h) {
    gw = gridLong;
    gh = Math.max(8, Math.round(gridLong * (short / long)));
  } else {
    gh = gridLong;
    gw = Math.max(8, Math.round(gridLong * (short / long)));
  }

  const luma = new Float32Array(gw * gh);
  let sum = 0;
  const sx = roi.w / gw;
  const sy = roi.h / gh;
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      const x = Math.min(roi.w - 1, Math.floor((gx + 0.5) * sx));
      const y = Math.min(roi.h - 1, Math.floor((gy + 0.5) * sy));
      const i = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const L =
        0.299 * frame.data[i] +
        0.587 * frame.data[i + 1] +
        0.114 * frame.data[i + 2];
      luma[gy * gw + gx] = L;
      sum += L;
    }
  }
  return { luma, gw, gh, mean: sum / (gw * gh) };
}

function analyzeCardBlob(
  base: Float32Array,
  cur: Float32Array,
  gw: number,
  gh: number,
  cfg: PresenceConfig,
): { isCardLike: boolean; score: number; blobFrac: number; aspect: number; mad: number } {
  const n = gw * gh;
  const mask = new Uint8Array(n);
  let changed = 0;
  let madSum = 0;

  for (let i = 0; i < n; i++) {
    const d = Math.abs(cur[i] - base[i]);
    madSum += d;
    if (d >= cfg.changeLuma) {
      mask[i] = 1;
      changed++;
    }
  }

  const mad = madSum / n;
  const blobFrac = changed / n;

  if (changed < 4) {
    return { isCardLike: false, score: mad * 0.3, blobFrac, aspect: 0, mad };
  }

  // Bounding box of changed cells
  let minX = gw;
  let minY = gh;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      if (!mask[y * gw + x]) continue;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
  }

  if (maxX < 0) {
    return { isCardLike: false, score: mad * 0.3, blobFrac, aspect: 0, mad };
  }

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const bboxCells = bw * bh;
  const bboxFrac = bboxCells / n;
  const aspect = bw / Math.max(1, bh);
  const fill = changed / bboxCells;

  // Reject uniform lighting: almost everything changed but weak structure
  const uniformWash =
    blobFrac > cfg.maxBlobFrac && fill > 0.85 && mad < cfg.minMad * 1.4;

  // Reject thin lines / borders: bbox very thin or tiny fill
  const thinLine = Math.min(bw, bh) <= 2 || fill < cfg.minFill;

  const sizeOk =
    bboxFrac >= cfg.minBBoxFrac &&
    bboxFrac <= cfg.maxBBoxFrac &&
    blobFrac >= cfg.minBlobFrac &&
    blobFrac <= cfg.maxBlobFrac;

  const aspectOk = aspect >= cfg.minAspect && aspect <= cfg.maxAspect;

  // Blob should be reasonably centered (not glued to one edge = overlay leak)
  const cx = (minX + maxX) / 2 / gw;
  const cy = (minY + maxY) / 2 / gh;
  const centered = cx > 0.12 && cx < 0.88 && cy > 0.12 && cy < 0.88;

  const isCardLike =
    !uniformWash &&
    !thinLine &&
    sizeOk &&
    aspectOk &&
    centered &&
    mad >= cfg.minMad &&
    fill >= cfg.minFill;

  // Score for UI / debug only
  let score = 0;
  if (mad >= cfg.minMad) score += Math.min(35, mad);
  if (sizeOk) score += 25;
  if (aspectOk) score += 15;
  if (fill >= cfg.minFill) score += 15;
  if (centered) score += 10;
  if (uniformWash || thinLine) score *= 0.2;

  return {
    isCardLike,
    score: Math.min(100, score),
    blobFrac,
    aspect,
    mad,
  };
}

function blendLuma(base: Float32Array, cur: Float32Array, alpha: number): void {
  const n = Math.min(base.length, cur.length);
  for (let i = 0; i < n; i++) {
    base[i] = base[i] * (1 - alpha) + cur[i] * alpha;
  }
}
