import type { ZoneId } from '@bk/shared';
import { centroid } from './geometry.js';
import type { CalibrationData, DetectionCandidate, Rect } from './types.js';
import { zoneForPoint } from './cardDetector.js';

/**
 * Detect physical RED (STAND) / BLUE (HIT) circular markers via HSV thresholds.
 */
export class MarkerDetector {
  detect(
    frame: ImageData,
    calibration: CalibrationData | null,
  ): { red: DetectionCandidate[]; blue: DetectionCandidate[] } {
    const red = this.detectColor(frame, calibration, 'RED', null);
    const blue = this.detectColor(frame, calibration, 'BLUE', null);
    return { red, blue };
  }

  /**
   * Scan only given player zone rects (camera path — no calibration rewrite).
   * RED = STAND, BLUE = HIT. Zone ownership = rect that contains the marker center.
   */
  detectInZones(
    frame: ImageData,
    zones: Array<{ zone: ZoneId; rect: Rect }>,
  ): { red: DetectionCandidate[]; blue: DetectionCandidate[] } {
    const playerZones = zones.filter((z) => z.zone.startsWith('PLAYER_'));
    const red = this.detectColor(frame, null, 'RED', playerZones);
    const blue = this.detectColor(frame, null, 'BLUE', playerZones);
    return { red, blue };
  }

  private detectColor(
    frame: ImageData,
    calibration: CalibrationData | null,
    color: 'RED' | 'BLUE',
    zoneRects: Array<{ zone: ZoneId; rect: Rect }> | null,
  ): DetectionCandidate[] {
    const w = frame.width;
    const h = frame.height;
    const mask = new Uint8Array(w * h);

    if (zoneRects?.length) {
      // Only scan inside player ROIs (fast + no cross-zone false hits)
      for (const { rect } of zoneRects) {
        const x0 = Math.max(0, Math.floor(rect.x));
        const y0 = Math.max(0, Math.floor(rect.y));
        const x1 = Math.min(w, Math.ceil(rect.x + rect.w));
        const y1 = Math.min(h, Math.ceil(rect.y + rect.h));
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const i = (y * w + x) * 4;
            const hsv = rgbToHsv(
              frame.data[i],
              frame.data[i + 1],
              frame.data[i + 2],
            );
            mask[y * w + x] = matchesMarker(hsv, color) ? 1 : 0;
          }
        }
      }
    } else {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = (y * w + x) * 4;
          const hsv = rgbToHsv(
            frame.data[i],
            frame.data[i + 1],
            frame.data[i + 2],
          );
          mask[y * w + x] = matchesMarker(hsv, color) ? 1 : 0;
        }
      }
    }

    const comps = blobBoxes(mask, w, h);
    const out: DetectionCandidate[] = [];
    for (const c of comps) {
      if (c.area < 80 || c.area > (w * h) / 8) continue;
      const bw = c.maxX - c.minX + 1;
      const bh = c.maxY - c.minY + 1;
      const ar = bw / (bh || 1);
      if (ar < 0.55 || ar > 1.8) continue; // roughly circular / oval
      const bbox: Rect = { x: c.minX, y: c.minY, w: bw, h: bh };
      const coid = centroid(bbox);
      let zone: ZoneId | null = null;
      if (zoneRects?.length) {
        for (const z of zoneRects) {
          if (
            coid.x >= z.rect.x &&
            coid.x <= z.rect.x + z.rect.w &&
            coid.y >= z.rect.y &&
            coid.y <= z.rect.y + z.rect.h
          ) {
            zone = z.zone;
            break;
          }
        }
      } else if (calibration) {
        zone = zoneForPoint(coid, calibration);
      }
      // Only player zones for actions
      if (!zone || !zone.startsWith('PLAYER_')) continue;
      out.push({
        id: `marker_${color}_${bbox.x}_${bbox.y}`,
        bbox,
        centroid: coid,
        zone,
        area: c.area,
        aspectRatio: ar,
        corners: [
          { x: bbox.x, y: bbox.y },
          { x: bbox.x + bbox.w, y: bbox.y },
          { x: bbox.x + bbox.w, y: bbox.y + bbox.h },
          { x: bbox.x, y: bbox.y + bbox.h },
        ],
      });
    }
    return out;
  }
}

function rgbToHsv(r: number, g: number, b: number): { h: number; s: number; v: number } {
  r /= 255;
  g /= 255;
  b /= 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  let h = 0;
  if (d !== 0) {
    if (max === r) h = ((g - b) / d) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  const s = max === 0 ? 0 : d / max;
  return { h, s, v: max };
}

function matchesMarker(
  hsv: { h: number; s: number; v: number },
  color: 'RED' | 'BLUE',
): boolean {
  if (hsv.s < 0.35 || hsv.v < 0.25) return false;
  if (color === 'RED') {
    return hsv.h <= 15 || hsv.h >= 345 || (hsv.h >= 0 && hsv.h <= 20);
  }
  // BLUE
  return hsv.h >= 190 && hsv.h <= 250;
}

function blobBoxes(mask: Uint8Array, w: number, h: number) {
  const seen = new Uint8Array(w * h);
  const out: Array<{ minX: number; maxX: number; minY: number; maxY: number; area: number }> = [];
  const qx = new Int32Array(w * h);
  const qy = new Int32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i] || seen[i]) continue;
      let head = 0;
      let tail = 0;
      qx[0] = x;
      qy[0] = y;
      tail = 1;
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
      out.push({ minX, maxX, minY, maxY, area });
    }
  }
  return out;
}
