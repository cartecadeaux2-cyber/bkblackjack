import type { ZoneId } from '@bk/shared';
import { centroid, pointInRect, transformPoint } from './geometry.js';
import type { CalibrationData, DetectionCandidate, Point2D, Rect } from './types.js';

/**
 * Detect card-like quadrilaterals inside calibrated ROIs.
 * Uses luminance + edge energy + connected component bounding boxes
 * with playing-card aspect ratio filtering (~1.4).
 *
 * Designed for ImageData frames from getImageData (camera).
 */
export class CardDetector {
  detect(
    frame: ImageData,
    calibration: CalibrationData | null,
    zonesFilter?: ZoneId[],
  ): DetectionCandidate[] {
    const results: DetectionCandidate[] = [];
    if (!calibration) {
      // Full-frame fallback (lower priority path)
      return this.detectInRect(frame, { x: 0, y: 0, w: frame.width, h: frame.height }, null);
    }

    const zoneIds = (zonesFilter ??
      (Object.keys(calibration.zones) as ZoneId[])).filter(
      (z) => !z.startsWith('BET_'),
    );

    for (const zone of zoneIds) {
      const tableRect = calibration.zones[zone];
      if (!tableRect) continue;
      const imageRect = tableRectToImage(tableRect, calibration);
      const local = this.detectInRect(frame, imageRect, zone);
      results.push(...local);
    }
    return results;
  }

  private detectInRect(
    frame: ImageData,
    roi: Rect,
    zone: ZoneId | null,
  ): DetectionCandidate[] {
    const clamped = clampRect(roi, frame.width, frame.height);
    if (clamped.w < 20 || clamped.h < 20) return [];

    const mask = buildInkMask(frame, clamped);
    const components = connectedComponents(mask, clamped.w, clamped.h);
    const out: DetectionCandidate[] = [];

    for (const c of components) {
      if (c.area < 400 || c.area > clamped.w * clamped.h * 0.85) continue;
      const bbox: Rect = {
        x: clamped.x + c.minX,
        y: clamped.y + c.minY,
        w: c.maxX - c.minX + 1,
        h: c.maxY - c.minY + 1,
      };
      const ar = bbox.h / (bbox.w || 1);
      // Playing card ≈ 1.4 portrait; allow landscape if rotated
      const portrait = ar >= 1.15 && ar <= 1.85;
      const landscape = 1 / ar >= 1.15 && 1 / ar <= 1.85;
      if (!portrait && !landscape) continue;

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

    // Non-max suppression for overlaps
    return nms(out, 0.4);
  }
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
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
}

function clampRect(r: Rect, w: number, h: number): Rect {
  const x = Math.max(0, Math.floor(r.x));
  const y = Math.max(0, Math.floor(r.y));
  const x2 = Math.min(w, Math.ceil(r.x + r.w));
  const y2 = Math.min(h, Math.ceil(r.y + r.h));
  return { x, y, w: Math.max(0, x2 - x), h: Math.max(0, y2 - y) };
}

function buildInkMask(frame: ImageData, roi: Rect): Uint8Array {
  const mask = new Uint8Array(roi.w * roi.h);
  // Adaptive: mark pixels significantly darker than local ROI mean (card edges / ink)
  let sum = 0;
  const luminances = new Float32Array(roi.w * roi.h);
  for (let y = 0; y < roi.h; y++) {
    for (let x = 0; x < roi.w; x++) {
      const si = ((roi.y + y) * frame.width + (roi.x + x)) * 4;
      const L = 0.299 * frame.data[si] + 0.587 * frame.data[si + 1] + 0.114 * frame.data[si + 2];
      luminances[y * roi.w + x] = L;
      sum += L;
    }
  }
  const mean = sum / luminances.length;
  // Card face is bright; background felt is green/darker — threshold bright blobs
  const thr = mean + 18;
  for (let i = 0; i < luminances.length; i++) {
    mask[i] = luminances[i] > thr ? 1 : 0;
  }
  // Morphological close (dilate then erode) 3x3
  return morphClose(mask, roi.w, roi.h);
}

function morphClose(mask: Uint8Array, w: number, h: number): Uint8Array {
  const dil = morph(mask, w, h, true);
  return morph(dil, w, h, false);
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
          if (dilate) v = v || m;
          else v = v && m;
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
      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let area = 0;
      while (head < tail) {
        const cx = qx[head];
        const cy = qy[head];
        head++;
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
          qy[tail] = ny;
          tail++;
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
      const interX = Math.max(0, Math.min(d.bbox.x + d.bbox.w, k.bbox.x + k.bbox.w) - Math.max(d.bbox.x, k.bbox.x));
      const interY = Math.max(0, Math.min(d.bbox.y + d.bbox.h, k.bbox.y + k.bbox.h) - Math.max(d.bbox.y, k.bbox.y));
      const inter = interX * interY;
      const union = d.area + k.area - inter;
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
  for (const [zone, rect] of Object.entries(calibration.zones)) {
    if (rect && pointInRect(tablePt, rect)) return zone as ZoneId;
  }
  return null;
}
