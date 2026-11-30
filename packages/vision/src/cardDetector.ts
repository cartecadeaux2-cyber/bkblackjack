import type { ZoneId } from '@bk/shared';
import { centroid, pointInRect, transformPoint } from './geometry.js';
import type { CalibrationData, DetectionCandidate, Point2D, Rect } from './types.js';

/** Per-zone empty-table stats + downsampled luma. */
export interface ZoneBaseline {
  zone: ZoneId;
  roi: Rect;
  luma: Float32Array;
  bw: number;
  bh: number;
  meanLuma: number;
  stdLuma: number;
  edgeMean: number;
}

export interface ZoneScore {
  zone: ZoneId;
  score: number;
  meanDiff: number;
  present: boolean;
}

/**
 * Card presence detector for locked ROIs.
 *
 * Strategy (in order):
 * 1) Zone score vs empty baseline (mean/std/edge) — reliable presence
 * 2) Pixel diff blob → tighter bbox when possible
 * 3) Without baseline: bright + edge fallback
 */
export class CardDetector {
  private baselines = new Map<ZoneId, ZoneBaseline>();
  private lastScores: ZoneScore[] = [];

  clearBaselines(): void {
    this.baselines.clear();
    this.lastScores = [];
  }

  hasBaselines(): boolean {
    return this.baselines.size > 0;
  }

  getLastScores(): ZoneScore[] {
    return this.lastScores;
  }

  captureBaselines(frame: ImageData, calibration: CalibrationData): void {
    this.baselines.clear();
    const zoneIds = (Object.keys(calibration.zones) as ZoneId[]).filter(
      (z) => !z.startsWith('BET_'),
    );
    for (const zone of zoneIds) {
      const tableRect = calibration.zones[zone];
      if (!tableRect || tableRect.w < 8 || tableRect.h < 8) continue;
      const imageRect = calibration.manualImageZones
        ? tableRect
        : tableRectToImage(tableRect, calibration);
      const clamped = clampRect(imageRect, frame.width, frame.height);
      if (clamped.w < 8 || clamped.h < 8) continue;
      this.baselines.set(zone, sampleBaseline(frame, clamped, zone));
    }
  }

  detect(
    frame: ImageData,
    calibration: CalibrationData | null,
    zonesFilter?: ZoneId[],
  ): DetectionCandidate[] {
    this.lastScores = [];
    if (!calibration) {
      return this.detectBrightFallback(
        frame,
        { x: 0, y: 0, w: frame.width, h: frame.height },
        null,
      );
    }

    const zoneIds = (
      zonesFilter ?? (Object.keys(calibration.zones) as ZoneId[])
    ).filter((z) => !z.startsWith('BET_'));

    const results: DetectionCandidate[] = [];

    for (const zone of zoneIds) {
      const tableRect = calibration.zones[zone];
      if (!tableRect || tableRect.w < 8 || tableRect.h < 8) continue;

      // ALWAYS use exact calibrated rect (same as baseline capture)
      const imageRect = calibration.manualImageZones
        ? tableRect
        : tableRectToImage(tableRect, calibration);
      const clamped = clampRect(imageRect, frame.width, frame.height);
      if (clamped.w < 12 || clamped.h < 12) continue;

      const baseline = this.baselines.get(zone) ?? null;

      if (baseline) {
        // Re-bind to exact baseline ROI (pixel-aligned)
        const roi = clampRect(baseline.roi, frame.width, frame.height);
        const scored = scoreAgainstBaseline(frame, roi, baseline);
        this.lastScores.push({
          zone,
          score: scored.score,
          meanDiff: scored.meanDiff,
          present: scored.present,
        });

        if (!scored.present) continue;

        // Prefer tight bbox from diff; else whole zone
        const tight = diffContentBBox(frame, roi, baseline);
        const bbox = tight ?? {
          x: roi.x + roi.w * 0.08,
          y: roi.y + roi.h * 0.08,
          w: roi.w * 0.84,
          h: roi.h * 0.84,
        };
        const ar = bbox.h / (bbox.w || 1);
        results.push(makeDet(bbox, zone, bbox.w * bbox.h, ar, scored.score));
      } else {
        const local = this.detectBrightFallback(frame, clamped, zone);
        const present = local.length > 0;
        this.lastScores.push({
          zone,
          score: present ? 20 : 0,
          meanDiff: 0,
          present,
        });
        results.push(...local);
      }
    }

    return nms(results, 0.4);
  }

  private detectBrightFallback(
    frame: ImageData,
    roi: Rect,
    zone: ZoneId | null,
  ): DetectionCandidate[] {
    const clamped = clampRect(roi, frame.width, frame.height);
    if (clamped.w < 12 || clamped.h < 12) return [];

    const mask = buildCardMask(frame, clamped);
    const edge = buildEdgeMask(frame, clamped);
    orInto(mask, edge);
    const closed = morphClose(mask, clamped.w, clamped.h);
    const components = connectedComponents(closed, clamped.w, clamped.h);
    const out: DetectionCandidate[] = [];
    const minArea = Math.max(40, clamped.w * clamped.h * 0.02);

    for (const c of components) {
      if (c.area < minArea) continue;
      const bbox: Rect = {
        x: clamped.x + c.minX,
        y: clamped.y + c.minY,
        w: c.maxX - c.minX + 1,
        h: c.maxY - c.minY + 1,
      };
      if (bbox.w < 8 || bbox.h < 8) continue;
      const ar = bbox.h / (bbox.w || 1);
      if (ar < 0.25 || ar > 4) continue;
      out.push(makeDet(bbox, zone, c.area, ar, 10));
    }
    return out;
  }
}

function makeDet(
  bbox: Rect,
  zone: ZoneId | null,
  area: number,
  ar: number,
  _score = 0,
): DetectionCandidate {
  return {
    id: `det_${Math.round(bbox.x)}_${Math.round(bbox.y)}`,
    bbox,
    centroid: centroid(bbox),
    zone,
    area,
    aspectRatio: ar,
    corners: [
      { x: bbox.x, y: bbox.y },
      { x: bbox.x + bbox.w, y: bbox.y },
      { x: bbox.x + bbox.w, y: bbox.y + bbox.h },
      { x: bbox.x, y: bbox.y + bbox.h },
    ],
  };
}

function tableRectToImage(r: Rect, cal: CalibrationData): Rect {
  const corners = [
    { x: r.x, y: r.y },
    { x: r.x + r.w, y: r.y },
    { x: r.x + r.w, y: r.y + r.h },
    { x: r.x, y: r.y + r.h },
  ].map((p) => transformPoint(cal.inverseHomography, p));
  const xs = corners.map((p) => p.x);
  const ys = corners.map((p) => p.y);
  return {
    x: Math.min(...xs),
    y: Math.min(...ys),
    w: Math.max(...xs) - Math.min(...xs),
    h: Math.max(...ys) - Math.min(...ys),
  };
}

function clampRect(r: Rect, w: number, h: number): Rect {
  const x = Math.max(0, Math.floor(r.x));
  const y = Math.max(0, Math.floor(r.y));
  const x2 = Math.min(w, Math.ceil(r.x + r.w));
  const y2 = Math.min(h, Math.ceil(r.y + r.h));
  return { x, y, w: Math.max(0, x2 - x), h: Math.max(0, y2 - y) };
}

function lumaAt(frame: ImageData, x: number, y: number): number {
  const si = (y * frame.width + x) * 4;
  return (
    0.299 * frame.data[si] +
    0.587 * frame.data[si + 1] +
    0.114 * frame.data[si + 2]
  );
}

function sampleBaseline(
  frame: ImageData,
  roi: Rect,
  zone: ZoneId,
): ZoneBaseline {
  const stride = 2;
  const bw = Math.max(1, Math.ceil(roi.w / stride));
  const bh = Math.max(1, Math.ceil(roi.h / stride));
  const luma = new Float32Array(bw * bh);
  let sum = 0;
  let sumSq = 0;
  let edgeSum = 0;
  let edgeN = 0;
  let n = 0;

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const x = Math.min(roi.w - 1, bx * stride);
      const y = Math.min(roi.h - 1, by * stride);
      const L = lumaAt(frame, roi.x + x, roi.y + y);
      luma[by * bw + bx] = L;
      sum += L;
      sumSq += L * L;
      n++;
    }
  }

  for (let y = 2; y < roi.h - 2; y += 4) {
    for (let x = 2; x < roi.w - 2; x += 4) {
      const gx =
        Math.abs(
          lumaAt(frame, roi.x + x + 2, roi.y + y) -
            lumaAt(frame, roi.x + x - 2, roi.y + y),
        );
      const gy =
        Math.abs(
          lumaAt(frame, roi.x + x, roi.y + y + 2) -
            lumaAt(frame, roi.x + x, roi.y + y - 2),
        );
      edgeSum += gx + gy;
      edgeN++;
    }
  }

  const mean = n ? sum / n : 0;
  const variance = n ? Math.max(0, sumSq / n - mean * mean) : 0;
  return {
    zone,
    roi: { ...roi },
    luma,
    bw,
    bh,
    meanLuma: mean,
    stdLuma: Math.sqrt(variance),
    edgeMean: edgeN ? edgeSum / edgeN : 0,
  };
}

function scoreAgainstBaseline(
  frame: ImageData,
  roi: Rect,
  baseline: ZoneBaseline,
): { score: number; meanDiff: number; present: boolean } {
  const { luma, bw, bh, meanLuma, stdLuma, edgeMean } = baseline;
  const strideX = roi.w / bw;
  const strideY = roi.h / bh;

  let sum = 0;
  let sumSq = 0;
  let sumAbsDiff = 0;
  let changed = 0;
  let n = 0;
  let edgeSum = 0;
  let edgeN = 0;
  const thr = Math.max(10, stdLuma * 1.5 + 8);

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const x = Math.min(roi.w - 1, Math.floor(bx * strideX));
      const y = Math.min(roi.h - 1, Math.floor(by * strideY));
      const L = lumaAt(frame, roi.x + x, roi.y + y);
      const base = luma[by * bw + bx];
      const d = Math.abs(L - base);
      sum += L;
      sumSq += L * L;
      sumAbsDiff += d;
      if (d >= thr) changed++;
      n++;
    }
  }

  for (let y = 2; y < roi.h - 2; y += 4) {
    for (let x = 2; x < roi.w - 2; x += 4) {
      const gx =
        Math.abs(
          lumaAt(frame, roi.x + x + 2, roi.y + y) -
            lumaAt(frame, roi.x + x - 2, roi.y + y),
        );
      const gy =
        Math.abs(
          lumaAt(frame, roi.x + x, roi.y + y + 2) -
            lumaAt(frame, roi.x + x, roi.y + y - 2),
        );
      edgeSum += gx + gy;
      edgeN++;
    }
  }

  const mean = n ? sum / n : 0;
  const variance = n ? Math.max(0, sumSq / n - mean * mean) : 0;
  const std = Math.sqrt(variance);
  const meanDiff = Math.abs(mean - meanLuma);
  const mad = n ? sumAbsDiff / n : 0;
  const changeFrac = n ? changed / n : 0;
  const curEdge = edgeN ? edgeSum / edgeN : 0;
  const edgeBoost = Math.max(0, curEdge - edgeMean);

  // Composite score — any strong cue triggers presence
  const score =
    meanDiff * 1.2 +
    mad * 0.9 +
    Math.abs(std - stdLuma) * 0.6 +
    edgeBoost * 0.35 +
    changeFrac * 40;

  // Low bar: white/printed card on felt should clear this easily
  const present = score >= 5 || meanDiff >= 4 || changeFrac >= 0.03 || mad >= 6;

  return { score, meanDiff, present };
}

function diffContentBBox(
  frame: ImageData,
  roi: Rect,
  baseline: ZoneBaseline,
): Rect | null {
  const { luma, bw, bh, stdLuma } = baseline;
  const strideX = roi.w / bw;
  const strideY = roi.h / bh;
  const thr = Math.max(12, stdLuma * 1.5 + 10);
  let minX = roi.w;
  let minY = roi.h;
  let maxX = 0;
  let maxY = 0;
  let changed = 0;

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const x = Math.min(roi.w - 1, Math.floor(bx * strideX));
      const y = Math.min(roi.h - 1, Math.floor(by * strideY));
      const L = lumaAt(frame, roi.x + x, roi.y + y);
      if (Math.abs(L - luma[by * bw + bx]) < thr) continue;
      changed++;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
  }

  if (changed < Math.max(4, bw * bh * 0.03)) return null;
  if (maxX <= minX || maxY <= minY) return null;

  const pad = 3;
  return {
    x: roi.x + Math.max(0, minX - pad),
    y: roi.y + Math.max(0, minY - pad),
    w: Math.min(roi.w, maxX - minX + 1 + pad * 2),
    h: Math.min(roi.h, maxY - minY + 1 + pad * 2),
  };
}

function buildEdgeMask(frame: ImageData, roi: Rect): Uint8Array {
  const w = roi.w;
  const h = roi.h;
  const mask = new Uint8Array(w * h);
  const step = 2;
  const mags: number[] = [];

  for (let y = step; y < h - step; y += step) {
    for (let x = step; x < w - step; x += step) {
      const l = lumaAt(frame, roi.x + x - step, roi.y + y);
      const r = lumaAt(frame, roi.x + x + step, roi.y + y);
      const u = lumaAt(frame, roi.x + x, roi.y + y - step);
      const d = lumaAt(frame, roi.x + x, roi.y + y + step);
      mags.push(Math.abs(r - l) + Math.abs(d - u));
    }
  }
  mags.sort((a, b) => a - b);
  const p60 = mags[Math.floor(mags.length * 0.6)] ?? 20;
  const thr = Math.max(22, p60 * 1.6);

  for (let y = step; y < h - step; y += step) {
    for (let x = step; x < w - step; x += step) {
      const l = lumaAt(frame, roi.x + x - step, roi.y + y);
      const r = lumaAt(frame, roi.x + x + step, roi.y + y);
      const u = lumaAt(frame, roi.x + x, roi.y + y - step);
      const d = lumaAt(frame, roi.x + x, roi.y + y + step);
      const m = Math.abs(r - l) + Math.abs(d - u);
      if (m < thr) continue;
      for (let dy = 0; dy < step && y + dy < h; dy++) {
        for (let dx = 0; dx < step && x + dx < w; dx++) {
          mask[(y + dy) * w + (x + dx)] = 1;
        }
      }
    }
  }
  return morph(morph(mask, w, h, true), w, h, true);
}

function orInto(a: Uint8Array, b: Uint8Array): void {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (b[i]) a[i] = 1;
}

function buildCardMask(frame: ImageData, roi: Rect): Uint8Array {
  const mask = new Uint8Array(roi.w * roi.h);
  const samples: number[] = [];
  const stride = 2;

  for (let y = 0; y < roi.h; y += stride * 2) {
    for (let x = 0; x < roi.w; x += stride * 2) {
      samples.push(lumaAt(frame, roi.x + x, roi.y + y));
    }
  }
  samples.sort((a, b) => a - b);
  const p20 = samples[Math.floor(samples.length * 0.2)] ?? 60;
  const thr = p20 + 18;

  for (let y = 0; y < roi.h; y += stride) {
    for (let x = 0; x < roi.w; x += stride) {
      const L = lumaAt(frame, roi.x + x, roi.y + y);
      if (L < thr) continue;
      for (let dy = 0; dy < stride && y + dy < roi.h; dy++) {
        for (let dx = 0; dx < stride && x + dx < roi.w; dx++) {
          mask[(y + dy) * roi.w + (x + dx)] = 1;
        }
      }
    }
  }
  return morphClose(mask, roi.w, roi.h);
}

function morphClose(mask: Uint8Array, w: number, h: number): Uint8Array {
  return morph(morph(morph(mask, w, h, true), w, h, true), w, h, false);
}

function morph(mask: Uint8Array, w: number, h: number, dilate: boolean): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = dilate ? 0 : 1;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const m = mask[ny * w + nx];
          if (dilate) v = m || v ? 1 : 0;
          else v = m && v ? 1 : 0;
        }
      }
      out[y * w + x] = v ? 1 : 0;
    }
  }
  return out;
}

interface Component {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  area: number;
}

function connectedComponents(mask: Uint8Array, w: number, h: number): Component[] {
  const seen = new Uint8Array(w * h);
  const comps: Component[] = [];
  const qx = new Int32Array(w * h);
  const qy = new Int32Array(w * h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i] || seen[i]) continue;
      let head = 0;
      let tail = 0;
      qx[tail] = x;
      qy[tail] = y;
      tail++;
      seen[i] = 1;
      let minX = x,
        maxX = x,
        minY = y,
        maxY = y,
        area = 0;
      while (head < tail) {
        const cx = qx[head];
        const cy = qy[head++];
        area++;
        minX = Math.min(minX, cx);
        maxX = Math.max(maxX, cx);
        minY = Math.min(minY, cy);
        maxY = Math.max(maxY, cy);
        for (const [dx, dy] of [
          [1, 0],
          [-1, 0],
          [0, 1],
          [0, -1],
        ] as const) {
          const nx = cx + dx;
          const ny = cy + dy;
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
          const ni = ny * w + nx;
          if (!mask[ni] || seen[ni]) continue;
          seen[ni] = 1;
          qx[tail] = nx;
          qy[tail++] = ny;
        }
      }
      comps.push({ minX, minY, maxX, maxY, area });
    }
  }
  return comps;
}

function nms(dets: DetectionCandidate[], thr: number): DetectionCandidate[] {
  const sorted = [...dets].sort((a, b) => b.area - a.area);
  const kept: DetectionCandidate[] = [];
  for (const d of sorted) {
    let ok = true;
    for (const k of kept) {
      const interX = Math.max(
        0,
        Math.min(d.bbox.x + d.bbox.w, k.bbox.x + k.bbox.w) - Math.max(d.bbox.x, k.bbox.x),
      );
      const interY = Math.max(
        0,
        Math.min(d.bbox.y + d.bbox.h, k.bbox.y + k.bbox.h) - Math.max(d.bbox.y, k.bbox.y),
      );
      const inter = interX * interY;
      const union = d.bbox.w * d.bbox.h + k.bbox.w * k.bbox.h - inter;
      if (union > 0 && inter / union > thr) {
        ok = false;
        break;
      }
    }
    if (ok) kept.push(d);
  }
  return kept;
}

export function zoneForPoint(
  p: Point2D,
  calibration: CalibrationData,
): ZoneId | null {
  const tablePt = calibration.manualImageZones
    ? p
    : transformPoint(calibration.homography, p);
  let best: ZoneId | null = null;
  let bestDist = Infinity;
  for (const [zone, rect] of Object.entries(calibration.zones)) {
    if (!rect || zone.startsWith('BET_')) continue;
    const expanded = {
      x: rect.x - rect.w * 0.06,
      y: rect.y - rect.h * 0.06,
      w: rect.w * 1.12,
      h: rect.h * 1.12,
    };
    if (pointInRect(tablePt, expanded)) {
      if (pointInRect(tablePt, rect)) return zone as ZoneId;
      const cx = rect.x + rect.w / 2;
      const cy = rect.y + rect.h / 2;
      const d = (tablePt.x - cx) ** 2 + (tablePt.y - cy) ** 2;
      if (d < bestDist) {
        bestDist = d;
        best = zone as ZoneId;
      }
    }
  }
  return best;
}

export function zoneForRect(
  bbox: Rect,
  calibration: CalibrationData,
): ZoneId | null {
  return zoneForPoint(centroid(bbox), calibration);
}
