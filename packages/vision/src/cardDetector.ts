import type { ZoneId } from '@bk/shared';
import { centroid, pointInRect, transformPoint } from './geometry.js';
import type { CalibrationData, DetectionCandidate, Point2D, Rect } from './types.js';

/** Per-zone empty-table luminance snapshot (downsampled). */
export interface ZoneBaseline {
  zone: ZoneId;
  roi: Rect;
  /** Downsampled luma, row-major, size bw×bh */
  luma: Float32Array;
  bw: number;
  bh: number;
  meanLuma: number;
}

/**
 * Detect cards inside locked zone ROIs.
 *
 * Primary cue: difference vs empty-zone baseline (captured at lock).
 * Secondary: Sobel edge energy (cards have strong borders).
 * Tertiary: adaptive bright-blob (legacy fallback without baseline).
 *
 * Why not YOLO here: no trained card weights in-repo; a COCO model won't see
 * playing cards. Baseline+edges is reliable on a phone without hosting a model.
 */
export class CardDetector {
  private baselines = new Map<ZoneId, ZoneBaseline>();

  clearBaselines(): void {
    this.baselines.clear();
  }

  hasBaselines(): boolean {
    return this.baselines.size > 0;
  }

  /**
   * Capture empty-table baselines for each calibrated zone.
   * Call while the zones have NO cards.
   */
  captureBaselines(frame: ImageData, calibration: CalibrationData): void {
    this.baselines.clear();
    const zoneIds = (Object.keys(calibration.zones) as ZoneId[]).filter(
      (z) => !z.startsWith('BET_'),
    );
    for (const zone of zoneIds) {
      const tableRect = calibration.zones[zone];
      if (!tableRect || tableRect.w < 8 || tableRect.h < 8) continue;
      const padded = padRect(tableRect, calibration.manualImageZones ? 0.02 : 0.08);
      const imageRect = calibration.manualImageZones
        ? padded
        : tableRectToImage(padded, calibration);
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
    if (!calibration) {
      return this.detectInRect(
        frame,
        { x: 0, y: 0, w: frame.width, h: frame.height },
        null,
        null,
      );
    }

    const zoneIds = (
      zonesFilter ?? (Object.keys(calibration.zones) as ZoneId[])
    ).filter((z) => !z.startsWith('BET_'));

    const padFrac = calibration.manualImageZones ? 0.04 : 0.1;
    const results: DetectionCandidate[] = [];

    for (const zone of zoneIds) {
      const tableRect = calibration.zones[zone];
      if (!tableRect || tableRect.w < 8 || tableRect.h < 8) continue;
      const padded = padRect(tableRect, padFrac);
      const imageRect = calibration.manualImageZones
        ? padded
        : tableRectToImage(padded, calibration);
      const baseline = this.baselines.get(zone) ?? null;
      const local = this.detectInRect(frame, imageRect, zone, baseline);
      results.push(...local);
    }
    return nms(results, 0.35);
  }

  private detectInRect(
    frame: ImageData,
    roi: Rect,
    zone: ZoneId | null,
    baseline: ZoneBaseline | null,
  ): DetectionCandidate[] {
    const clamped = clampRect(roi, frame.width, frame.height);
    if (clamped.w < 12 || clamped.h < 12) return [];

    let mask: Uint8Array;
    if (baseline) {
      mask = buildDiffMask(frame, clamped, baseline);
      // Soft-OR edge mask so white-on-white / similar luma still pops
      const edge = buildEdgeMask(frame, clamped);
      orInto(mask, edge);
    } else {
      const bright = buildCardMask(frame, clamped);
      const edge = buildEdgeMask(frame, clamped);
      mask = bright;
      orInto(mask, edge);
    }

    mask = morphClose(mask, clamped.w, clamped.h);

    const components = connectedComponents(mask, clamped.w, clamped.h);
    const out: DetectionCandidate[] = [];
    const minArea = Math.max(60, clamped.w * clamped.h * 0.012);
    const maxArea = clamped.w * clamped.h * 0.98;

    for (const c of components) {
      if (c.area < minArea || c.area > maxArea) continue;
      const bbox: Rect = {
        x: clamped.x + c.minX,
        y: clamped.y + c.minY,
        w: c.maxX - c.minX + 1,
        h: c.maxY - c.minY + 1,
      };
      if (bbox.w < 10 || bbox.h < 10) continue;
      const ar = bbox.h / (bbox.w || 1);
      if (ar < 0.3 || ar > 3.5) continue;

      const fill = c.area / (bbox.w * bbox.h || 1);
      if (fill < 0.18) continue;

      out.push(makeDet(bbox, zone, c.area, ar));
    }

    // Zone-level occupancy: if mean abs-diff is high but blobs fragmented,
    // still report the bounding box of all changed pixels.
    if (out.length === 0 && baseline) {
      const occ = occupancyBBox(frame, clamped, baseline);
      if (occ) out.push(makeDet(occ.bbox, zone, occ.area, occ.ar));
    }

    return out;
  }
}

function makeDet(
  bbox: Rect,
  zone: ZoneId | null,
  area: number,
  ar: number,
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

function padRect(r: Rect, frac: number): Rect {
  const px = r.w * frac;
  const py = r.h * frac;
  return { x: r.x - px, y: r.y - py, w: r.w + 2 * px, h: r.h + 2 * py };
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

function sampleBaseline(
  frame: ImageData,
  roi: Rect,
  zone: ZoneId,
): ZoneBaseline {
  const stride = 2;
  const bw = Math.ceil(roi.w / stride);
  const bh = Math.ceil(roi.h / stride);
  const luma = new Float32Array(bw * bh);
  let sum = 0;
  let n = 0;
  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const x = Math.min(roi.w - 1, bx * stride);
      const y = Math.min(roi.h - 1, by * stride);
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const L =
        0.299 * frame.data[si] +
        0.587 * frame.data[si + 1] +
        0.114 * frame.data[si + 2];
      luma[by * bw + bx] = L;
      sum += L;
      n++;
    }
  }
  return { zone, roi: { ...roi }, luma, bw, bh, meanLuma: n ? sum / n : 0 };
}

/**
 * Pixel-wise abs luma diff vs empty baseline.
 * Threshold adapts to baseline noise (MAD of a sparse sample).
 */
function buildDiffMask(
  frame: ImageData,
  roi: Rect,
  baseline: ZoneBaseline,
): Uint8Array {
  const mask = new Uint8Array(roi.w * roi.h);
  const { luma, bw, bh } = baseline;
  const strideX = roi.w / bw;
  const strideY = roi.h / bh;

  // Estimate noise from a sparse sample of diffs (assumes mostly empty or card)
  const samples: number[] = [];
  for (let by = 0; by < bh; by += 2) {
    for (let bx = 0; bx < bw; bx += 2) {
      const x = Math.min(roi.w - 1, Math.floor(bx * strideX));
      const y = Math.min(roi.h - 1, Math.floor(by * strideY));
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const L =
        0.299 * frame.data[si] +
        0.587 * frame.data[si + 1] +
        0.114 * frame.data[si + 2];
      samples.push(Math.abs(L - luma[by * bw + bx]));
    }
  }
  samples.sort((a, b) => a - b);
  const med = samples[Math.floor(samples.length * 0.5)] ?? 8;
  // Card change is typically >> felt noise; keep thr low but above noise
  const thr = Math.max(18, Math.min(42, med * 2.8 + 10));

  for (let y = 0; y < roi.h; y++) {
    for (let x = 0; x < roi.w; x++) {
      const bx = Math.min(bw - 1, Math.floor(x / strideX));
      const by = Math.min(bh - 1, Math.floor(y / strideY));
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const L =
        0.299 * frame.data[si] +
        0.587 * frame.data[si + 1] +
        0.114 * frame.data[si + 2];
      const d = Math.abs(L - luma[by * bw + bx]);
      if (d >= thr) mask[y * roi.w + x] = 1;
    }
  }
  return mask;
}

/** Soft occupancy bbox when change is spread out. */
function occupancyBBox(
  frame: ImageData,
  roi: Rect,
  baseline: ZoneBaseline,
): { bbox: Rect; area: number; ar: number } | null {
  const { luma, bw, bh } = baseline;
  const strideX = roi.w / bw;
  const strideY = roi.h / bh;
  let sumDiff = 0;
  let changed = 0;
  let minX = roi.w;
  let minY = roi.h;
  let maxX = 0;
  let maxY = 0;
  const thr = 22;

  for (let by = 0; by < bh; by++) {
    for (let bx = 0; bx < bw; bx++) {
      const x = Math.min(roi.w - 1, Math.floor(bx * strideX));
      const y = Math.min(roi.h - 1, Math.floor(by * strideY));
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const L =
        0.299 * frame.data[si] +
        0.587 * frame.data[si + 1] +
        0.114 * frame.data[si + 2];
      const d = Math.abs(L - luma[by * bw + bx]);
      sumDiff += d;
      if (d >= thr) {
        changed++;
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
      }
    }
  }

  const meanDiff = sumDiff / (bw * bh || 1);
  const changeFrac = changed / (bw * bh || 1);
  // Need a clear change covering a meaningful part of the zone
  if (meanDiff < 12 || changeFrac < 0.06) return null;
  if (maxX <= minX || maxY <= minY) return null;

  const pad = 2;
  const bbox: Rect = {
    x: roi.x + Math.max(0, minX - pad),
    y: roi.y + Math.max(0, minY - pad),
    w: Math.min(roi.w, maxX - minX + 1 + pad * 2),
    h: Math.min(roi.h, maxY - minY + 1 + pad * 2),
  };
  const ar = bbox.h / (bbox.w || 1);
  if (ar < 0.25 || ar > 4) return null;
  return { bbox, area: bbox.w * bbox.h * changeFrac, ar };
}

/**
 * Fast gradient edge mask (stride-2) — cards have strong borders vs soft felt.
 */
function buildEdgeMask(frame: ImageData, roi: Rect): Uint8Array {
  const w = roi.w;
  const h = roi.h;
  const mask = new Uint8Array(w * h);
  const step = 2;
  const mags: number[] = [];

  for (let y = step; y < h - step; y += step) {
    for (let x = step; x < w - step; x += step) {
      const c = lumaAt(frame, roi.x + x, roi.y + y);
      const l = lumaAt(frame, roi.x + x - step, roi.y + y);
      const r = lumaAt(frame, roi.x + x + step, roi.y + y);
      const u = lumaAt(frame, roi.x + x, roi.y + y - step);
      const d = lumaAt(frame, roi.x + x, roi.y + y + step);
      const m = Math.abs(r - l) + Math.abs(d - u);
      mags.push(m);
    }
  }
  mags.sort((a, b) => a - b);
  const p60 = mags[Math.floor(mags.length * 0.6)] ?? 20;
  const thr = Math.max(28, p60 * 1.8);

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

function lumaAt(frame: ImageData, x: number, y: number): number {
  const si = (y * frame.width + x) * 4;
  return (
    0.299 * frame.data[si] +
    0.587 * frame.data[si + 1] +
    0.114 * frame.data[si + 2]
  );
}

function orInto(a: Uint8Array, b: Uint8Array): void {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    if (b[i]) a[i] = 1;
  }
}

/**
 * Adaptive card mask (fallback without baseline):
 * bright outliers vs local felt.
 */
function buildCardMask(frame: ImageData, roi: Rect): Uint8Array {
  const mask = new Uint8Array(roi.w * roi.h);
  const samples: number[] = [];
  const stride = 2;

  for (let y = 0; y < roi.h; y += stride * 2) {
    for (let x = 0; x < roi.w; x += stride * 2) {
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const L =
        0.299 * frame.data[si] +
        0.587 * frame.data[si + 1] +
        0.114 * frame.data[si + 2];
      samples.push(L);
    }
  }

  samples.sort((a, b) => a - b);
  // Use low percentile as felt — if a card already fills the zone this fails,
  // which is why baseline mode is preferred.
  const p25 = samples[Math.floor(samples.length * 0.25)] ?? 70;
  const thr = p25 + 22;
  const absMin = Math.min(100, thr);

  for (let y = 0; y < roi.h; y += stride) {
    for (let x = 0; x < roi.w; x += stride) {
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const r = frame.data[si];
      const g = frame.data[si + 1];
      const b = frame.data[si + 2];
      const L = 0.299 * r + 0.587 * g + 0.114 * b;
      const isStrongGreen = g > r + 18 && g > b + 14 && L < 190;
      const isCard = !isStrongGreen && L >= absMin && L >= thr;
      if (!isCard) continue;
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
  let m = morph(mask, w, h, true);
  m = morph(m, w, h, true);
  return morph(m, w, h, false);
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
    const expanded = padRect(rect, 0.06);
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
  const pts = [
    { x: bbox.x, y: bbox.y },
    { x: bbox.x + bbox.w, y: bbox.y },
    { x: bbox.x + bbox.w, y: bbox.y + bbox.h },
    { x: bbox.x, y: bbox.y + bbox.h },
    centroid(bbox),
  ];
  const votes = new Map<ZoneId, number>();
  for (const p of pts) {
    const z = zoneForPoint(p, calibration);
    if (!z) continue;
    votes.set(z, (votes.get(z) ?? 0) + 1);
  }
  let best: ZoneId | null = null;
  let bestN = 0;
  for (const [z, n] of votes) {
    if (n > bestN) {
      bestN = n;
      best = z;
    }
  }
  return best ?? zoneForPoint(centroid(bbox), calibration);
}
