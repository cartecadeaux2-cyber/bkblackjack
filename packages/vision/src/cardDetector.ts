import type { ZoneId } from '@bk/shared';
import { centroid, pointInRect, transformPoint } from './geometry.js';
import type { CalibrationData, DetectionCandidate, Point2D, Rect } from './types.js';

/**
 * Detect bright card-like blobs inside calibrated ROIs.
 * Felt (green) is rejected; white/cream faces kept. Works for cards
 * rotated at arbitrary angles (AABB + wide aspect tolerance).
 */
export class CardDetector {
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
      );
    }

    const zoneIds = (
      zonesFilter ?? (Object.keys(calibration.zones) as ZoneId[])
    ).filter((z) => !z.startsWith('BET_'));

    // Manual taps are already exact — tiny pad only. Auto zones need more slack.
    const padFrac = calibration.manualImageZones ? 0.03 : 0.12;

    const results: DetectionCandidate[] = [];
    for (const zone of zoneIds) {
      const tableRect = calibration.zones[zone];
      if (!tableRect) continue;
      const padded = padRect(tableRect, padFrac);
      const imageRect = tableRectToImage(padded, calibration);
      const local = this.detectInRect(frame, imageRect, zone);
      results.push(...local);
    }
    return nms(results, 0.35);
  }

  private detectInRect(
    frame: ImageData,
    roi: Rect,
    zone: ZoneId | null,
  ): DetectionCandidate[] {
    const clamped = clampRect(roi, frame.width, frame.height);
    if (clamped.w < 16 || clamped.h < 16) return [];

    const mask = buildCardMask(frame, clamped);
    const components = connectedComponents(mask, clamped.w, clamped.h);
    const out: DetectionCandidate[] = [];
    const minArea = Math.max(180, (clamped.w * clamped.h) * 0.008);
    const maxArea = clamped.w * clamped.h * 0.9;

    for (const c of components) {
      if (c.area < minArea || c.area > maxArea) continue;
      const bbox: Rect = {
        x: clamped.x + c.minX,
        y: clamped.y + c.minY,
        w: c.maxX - c.minX + 1,
        h: c.maxY - c.minY + 1,
      };
      const ar = bbox.h / (bbox.w || 1);
      // Any orientation: portrait, landscape, or near-square (angled card AABB)
      const ok =
        (ar >= 0.55 && ar <= 2.2) ||
        (1 / ar >= 0.55 && 1 / ar <= 2.2);
      if (!ok) continue;
      // Reject tiny thin noise
      if (bbox.w < 14 || bbox.h < 14) continue;

      const corners: Point2D[] = [
        { x: bbox.x, y: bbox.y },
        { x: bbox.x + bbox.w, y: bbox.y },
        { x: bbox.x + bbox.w, y: bbox.y + bbox.h },
        { x: bbox.x, y: bbox.y + bbox.h },
      ];

      out.push({
        id: `det_${bbox.x}_${bbox.y}`,
        bbox,
        centroid: centroid(bbox),
        zone,
        area: c.area,
        aspectRatio: ar,
        corners,
      });
    }

    return out;
  }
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

/** Bright non-green pixels = card face (felt is green). Stride 2 for speed. */
function buildCardMask(frame: ImageData, roi: Rect): Uint8Array {
  const mask = new Uint8Array(roi.w * roi.h);
  const stride = 2;
  for (let y = 0; y < roi.h; y += stride) {
    for (let x = 0; x < roi.w; x += stride) {
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const r = frame.data[si];
      const g = frame.data[si + 1];
      const b = frame.data[si + 2];
      const L = 0.299 * r + 0.587 * g + 0.114 * b;
      // Green felt: G dominates and not too bright white
      const isGreenFelt = g > r + 12 && g > b + 8 && L < 200;
      const isCard = L > 145 && !isGreenFelt;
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
  return morph(morph(mask, w, h, true), w, h, false);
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
          if (dilate) v = v || m ? 1 : 0;
          else v = v && m ? 1 : 0;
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
  const tablePt = transformPoint(calibration.homography, p);
  // Prefer player/dealer zones with small margin expansion
  let best: ZoneId | null = null;
  let bestDist = Infinity;
  for (const [zone, rect] of Object.entries(calibration.zones)) {
    if (!rect || zone.startsWith('BET_')) continue;
    const expanded = padRect(rect, 0.08);
    if (pointInRect(tablePt, expanded)) {
      // Prefer exact containment; else nearest center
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

/** Assign zone by max overlap of bbox with table zones (any orientation). */
export function zoneForRect(
  bbox: Rect,
  calibration: CalibrationData,
): ZoneId | null {
  const corners = [
    { x: bbox.x, y: bbox.y },
    { x: bbox.x + bbox.w, y: bbox.y },
    { x: bbox.x + bbox.w, y: bbox.y + bbox.h },
    { x: bbox.x, y: bbox.y + bbox.h },
    centroid(bbox),
  ];
  const votes = new Map<ZoneId, number>();
  for (const p of corners) {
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
