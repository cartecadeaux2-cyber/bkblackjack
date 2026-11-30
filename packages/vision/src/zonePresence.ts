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
  /** Raw instant signal 0..100 from image vs empty baseline */
  score: number;
  meanDiff: number;
  edgeRatio: number;
  confirmProgress: number;
  framesInPhase: number;
}

interface ZoneRuntime {
  zone: ZoneId;
  roi: Rect;
  /** Downsampled RGB baseline (empty table), length bw*bh*3 */
  baseRgb: Float32Array;
  bw: number;
  bh: number;
  meanR: number;
  meanG: number;
  meanB: number;
  edgeMean: number;
  phase: PresencePhase;
  framesInPhase: number;
  lastScore: number;
  lastMeanDiff: number;
  lastEdgeRatio: number;
}

export interface PresenceConfig {
  /** Instant score above this → treat as "occupied" candidate */
  enterScore: number;
  /** Instant score below this → treat as "empty" candidate */
  exitScore: number;
  /** Consecutive occupied frames to confirm PRESENT */
  confirmFrames: number;
  /** Consecutive empty frames to confirm ABSENT */
  clearFrames: number;
  sampleStride: number;
}

const DEFAULTS: PresenceConfig = {
  enterScore: 12,
  exitScore: 7,
  confirmFrames: 3,
  clearFrames: 4,
  sampleStride: 2,
};

/**
 * Continuous per-zone card PRESENCE from camera pixels.
 * Does NOT identify rank — only ABSENT ↔ PRESENT via empty-baseline diff.
 * Works with any physical cards (YOLO optional later for ID).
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
      const roi = clampRect(rect, frame.width, frame.height);
      if (roi.w < 12 || roi.h < 12) continue;
      const sampled = sampleRoi(frame, roi, this.cfg.sampleStride);
      this.zones.set(zone, {
        zone,
        roi: { ...roi },
        baseRgb: sampled.rgb,
        bw: sampled.bw,
        bh: sampled.bh,
        meanR: sampled.meanR,
        meanG: sampled.meanG,
        meanB: sampled.meanB,
        edgeMean: sampled.edgeMean,
        phase: 'ABSENT',
        framesInPhase: 0,
        lastScore: 0,
        lastMeanDiff: 0,
        lastEdgeRatio: 1,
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
      // Keep original baseline ROI (frozen at capture) — do not drift with pad
      const roi = clampRect(rt.roi, frame.width, frame.height);
      const cur = sampleRoi(frame, roi, this.cfg.sampleStride, rt.bw, rt.bh);
      const mad = meanAbsDiffRgb(rt.baseRgb, cur.rgb);
      const meanDiff =
        (Math.abs(cur.meanR - rt.meanR) +
          Math.abs(cur.meanG - rt.meanG) +
          Math.abs(cur.meanB - rt.meanB)) /
        3;
      const edgeRatio = rt.edgeMean > 1 ? cur.edgeMean / rt.edgeMean : 1;
      const edgeBoost = Math.max(0, (edgeRatio - 1) * 18);

      // Score 0..100 — card on felt typically 25–80
      const score = Math.min(
        100,
        mad * 1.1 + meanDiff * 0.85 + edgeBoost + (mad > 8 ? 8 : 0),
      );

      rt.lastScore = score;
      rt.lastMeanDiff = meanDiff;
      rt.lastEdgeRatio = edgeRatio;

      const occupied = score >= this.cfg.enterScore;
      const empty = score <= this.cfg.exitScore;
      this.advance(rt, occupied, empty);

      // Slow baseline adapt only while firmly ABSENT (lighting drift)
      if (rt.phase === 'ABSENT' && rt.framesInPhase > 45 && score < this.cfg.exitScore) {
        blendBaseline(rt, cur.rgb, 0.02);
        rt.meanR = rt.meanR * 0.98 + cur.meanR * 0.02;
        rt.meanG = rt.meanG * 0.98 + cur.meanG * 0.02;
        rt.meanB = rt.meanB * 0.98 + cur.meanB * 0.02;
        rt.edgeMean = rt.edgeMean * 0.98 + cur.edgeMean * 0.02;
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
        present: rt.phase === 'PRESENT',
        score: Math.round(score * 10) / 10,
        meanDiff: Math.round(meanDiff * 10) / 10,
        edgeRatio: Math.round(edgeRatio * 100) / 100,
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
          }
        } else {
          rt.phase = 'ABSENT';
          rt.framesInPhase = 0;
        }
        break;
      case 'PRESENT':
        if (empty) {
          rt.phase = 'REMOVING';
          rt.framesInPhase = 1;
        } else {
          rt.framesInPhase += 1;
        }
        break;
      case 'REMOVING':
        if (empty) {
          rt.framesInPhase += 1;
          if (rt.framesInPhase >= this.cfg.clearFrames) {
            rt.phase = 'ABSENT';
            rt.framesInPhase = 0;
          }
        } else if (occupied) {
          rt.phase = 'PRESENT';
          rt.framesInPhase = 0;
        } else {
          rt.framesInPhase += 1;
        }
        break;
    }
  }
}

function clampRect(r: Rect, w: number, h: number): Rect {
  const x = Math.max(0, Math.floor(r.x));
  const y = Math.max(0, Math.floor(r.y));
  const x2 = Math.min(w, Math.ceil(r.x + r.w));
  const y2 = Math.min(h, Math.ceil(r.y + r.h));
  return { x, y, w: Math.max(0, x2 - x), h: Math.max(0, y2 - y) };
}

function sampleRoi(
  frame: ImageData,
  roi: Rect,
  stride: number,
  fixedBw?: number,
  fixedBh?: number,
): {
  rgb: Float32Array;
  bw: number;
  bh: number;
  meanR: number;
  meanG: number;
  meanB: number;
  edgeMean: number;
} {
  const bw = fixedBw ?? Math.max(1, Math.ceil(roi.w / stride));
  const bh = fixedBh ?? Math.max(1, Math.ceil(roi.h / stride));
  const rgb = new Float32Array(bw * bh * 3);
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let n = 0;
  const sx = roi.w / bw;
  const sy = roi.h / bh;

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const x = Math.min(roi.w - 1, Math.floor(bx * sx));
      const y = Math.min(roi.h - 1, Math.floor(by * sy));
      const i = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const r = frame.data[i];
      const g = frame.data[i + 1];
      const b = frame.data[i + 2];
      const o = (by * bw + bx) * 3;
      rgb[o] = r;
      rgb[o + 1] = g;
      rgb[o + 2] = b;
      sumR += r;
      sumG += g;
      sumB += b;
      n++;
    }
  }

  let edgeSum = 0;
  let edgeN = 0;
  for (let by = 1; by < bh - 1; by += 1) {
    for (let bx = 1; bx < bw - 1; bx += 1) {
      const o = (by * bw + bx) * 3;
      const L = 0.299 * rgb[o] + 0.587 * rgb[o + 1] + 0.114 * rgb[o + 2];
      const oL = (by * bw + (bx - 1)) * 3;
      const oR = (by * bw + (bx + 1)) * 3;
      const oU = ((by - 1) * bw + bx) * 3;
      const oD = ((by + 1) * bw + bx) * 3;
      const lL = 0.299 * rgb[oL] + 0.587 * rgb[oL + 1] + 0.114 * rgb[oL + 2];
      const lR = 0.299 * rgb[oR] + 0.587 * rgb[oR + 1] + 0.114 * rgb[oR + 2];
      const lU = 0.299 * rgb[oU] + 0.587 * rgb[oU + 1] + 0.114 * rgb[oU + 2];
      const lD = 0.299 * rgb[oD] + 0.587 * rgb[oD + 1] + 0.114 * rgb[oD + 2];
      edgeSum += Math.abs(lR - lL) + Math.abs(lD - lU) + Math.abs(L - lL) * 0.1;
      edgeN++;
    }
  }

  return {
    rgb,
    bw,
    bh,
    meanR: n ? sumR / n : 0,
    meanG: n ? sumG / n : 0,
    meanB: n ? sumB / n : 0,
    edgeMean: edgeN ? edgeSum / edgeN : 0,
  };
}

function meanAbsDiffRgb(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  if (!n) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += Math.abs(a[i] - b[i]);
  return sum / n;
}

function blendBaseline(rt: ZoneRuntime, cur: Float32Array, alpha: number): void {
  const n = Math.min(rt.baseRgb.length, cur.length);
  for (let i = 0; i < n; i++) {
    rt.baseRgb[i] = rt.baseRgb[i] * (1 - alpha) + cur[i] * alpha;
  }
}
