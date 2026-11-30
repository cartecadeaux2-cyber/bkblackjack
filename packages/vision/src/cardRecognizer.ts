import type { Rank, Suit } from '@bk/shared';
import {
  buildProceduralTemplates,
  CardClassifier,
  crop,
  warpQuadToRect,
} from './classifier.js';
import type { Point2D, Rect } from './types.js';

export type CardIdStatus = 'identified' | 'unknown' | 'unavailable';

export interface CardIdResult {
  rank: Rank | null;
  suit: Suit | null;
  /** e.g. QD, AH — null if unknown */
  code: string | null;
  confidence: number;
  provider: 'local' | 'gemini' | 'none';
  status: CardIdStatus;
}

export interface CardRecognizer {
  readonly name: string;
  isAvailable(): boolean;
  recognize(cardImage: ImageData): Promise<CardIdResult> | CardIdResult;
}

function codeOf(rank: Rank, suit: Suit): string {
  const letter =
    suit === 'SPADES' ? 'S' : suit === 'HEARTS' ? 'H' : suit === 'DIAMONDS' ? 'D' : 'C';
  return `${rank}${letter}`;
}

/**
 * Local rank/suit via NCC templates on rectified card crop.
 * Never invents — returns unknown when confidence is low.
 */
export class LocalCardRecognizer implements CardRecognizer {
  readonly name = 'local';
  private classifier = new CardClassifier();
  private minConfidence: number;

  constructor(minConfidence = 0.5) {
    this.minConfidence = minConfidence;
    // Larger templates = more discriminative corner match
    this.classifier.setTemplates(buildProceduralTemplates(36, 52));
  }

  isAvailable(): boolean {
    return true;
  }

  recognize(cardImage: ImageData): CardIdResult {
    const prepared = enhanceCardImage(cardImage);
    const cls = this.classifier.classify(prepared);
    if (cls.isFaceDown) {
      return {
        rank: null,
        suit: null,
        code: null,
        confidence: cls.confidence,
        provider: 'local',
        status: 'unknown',
      };
    }
    if (
      !cls.rank ||
      !cls.suit ||
      cls.confidence < this.minConfidence
    ) {
      return {
        rank: null,
        suit: null,
        code: null,
        confidence: cls.confidence,
        provider: 'local',
        status: 'unknown',
      };
    }
    return {
      rank: cls.rank,
      suit: cls.suit,
      code: codeOf(cls.rank, cls.suit),
      confidence: cls.confidence,
      provider: 'local',
      status: 'identified',
    };
  }
}

/**
 * Tries providers in order. First identified wins.
 * Failures never invent cards.
 */
export class FallbackCardRecognizer implements CardRecognizer {
  readonly name = 'fallback';
  constructor(private providers: CardRecognizer[]) {}

  isAvailable(): boolean {
    return this.providers.some((p) => p.isAvailable());
  }

  async recognize(cardImage: ImageData): Promise<CardIdResult> {
    let bestUnknown: CardIdResult = {
      rank: null,
      suit: null,
      code: null,
      confidence: 0,
      provider: 'none',
      status: 'unknown',
    };

    for (const p of this.providers) {
      if (!p.isAvailable()) continue;
      try {
        const r = await Promise.resolve(p.recognize(cardImage));
        if (r.status === 'identified' && r.rank && r.suit && r.code) {
          return r;
        }
        if (r.confidence > bestUnknown.confidence) bestUnknown = r;
      } catch {
        /* provider failed — try next */
      }
    }
    return bestUnknown;
  }
}

export interface CardCropResult {
  image: ImageData;
  width: number;
  height: number;
  /** true when a tight card blob was found inside the zone */
  tight: boolean;
  /** card bbox fraction of zone (0..1) */
  coverFrac: number;
}

/** Soft contrast stretch + mild upscale for index readability */
export function enhanceCardImage(img: ImageData): ImageData {
  // Target readable index: ~320–448 on long side, keep aspect
  const long = Math.max(img.width, img.height);
  const targetLong = Math.max(long, 360);
  const scale = Math.min(2.5, targetLong / Math.max(1, long));
  const tw = Math.max(96, Math.round(img.width * scale));
  const th = Math.max(140, Math.round(img.height * scale));
  const scaled = resizeRgbaBilinear(img, tw, th);

  // Percentile stretch on luma
  const lumas: number[] = [];
  for (let i = 0; i < scaled.data.length; i += 16) {
    lumas.push(
      0.299 * scaled.data[i] +
        0.587 * scaled.data[i + 1] +
        0.114 * scaled.data[i + 2],
    );
  }
  lumas.sort((a, b) => a - b);
  const lo = lumas[Math.floor(lumas.length * 0.05)] ?? 0;
  const hi = lumas[Math.floor(lumas.length * 0.95)] ?? 255;
  const range = Math.max(1, hi - lo);
  for (let i = 0; i < scaled.data.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const v = ((scaled.data[i + c] - lo) / range) * 255;
      scaled.data[i + c] = Math.max(0, Math.min(255, v));
    }
  }
  return scaled;
}

/**
 * From a zone ROI ImageData: find the card-like blob (CARD ROI)
 * and return a rectified portrait crop. Falls back to inset zone ROI.
 */
export function extractRectifiedCard(zoneImg: ImageData): ImageData {
  return extractCardCrop(zoneImg).image;
}

/** Full card-crop with metadata for logs / Gemini HQ encode. */
export function extractCardCrop(
  zoneImg: ImageData,
  opts: { fast?: boolean } = {},
): CardCropResult {
  const inset = Math.max(
    4,
    Math.round(Math.min(zoneImg.width, zoneImg.height) * 0.06),
  );
  const work = crop(zoneImg, {
    x: inset,
    y: inset,
    w: Math.max(8, zoneImg.width - inset * 2),
    h: Math.max(8, zoneImg.height - inset * 2),
  });

  const blob = findCardBlobQuad(work);
  // Fast local path: smaller warp; Gemini fallback can re-upscale via JPEG HQ
  const outW = opts.fast ? 180 : 320;
  const outH = opts.fast ? 252 : 448;

  if (blob && blob.length === 4) {
    const bw = Math.abs(blob[1].x - blob[0].x);
    const bh = Math.abs(blob[2].y - blob[1].y);
    const coverFrac = (bw * bh) / Math.max(1, work.width * work.height);
    const warped = warpQuadToRect(work, blob, outW, outH);
    const image = opts.fast ? warped : enhanceCardImage(warped);
    return {
      image,
      width: image.width,
      height: image.height,
      tight: true,
      coverFrac,
    };
  }

  const image = opts.fast ? work : enhanceCardImage(work);
  return {
    image,
    width: image.width,
    height: image.height,
    tight: false,
    coverFrac: 1,
  };
}

/** Grab ImageData for a rect from a canvas */
export function canvasRectToImageData(
  canvas: HTMLCanvasElement,
  rect: Rect,
): ImageData {
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  const x = Math.max(0, Math.floor(rect.x));
  const y = Math.max(0, Math.floor(rect.y));
  const w = Math.max(1, Math.min(canvas.width - x, Math.round(rect.w)));
  const h = Math.max(1, Math.min(canvas.height - y, Math.round(rect.h)));
  return ctx.getImageData(x, y, w, h);
}

function findCardBlobQuad(img: ImageData): Point2D[] | null {
  const { width: w, height: h, data } = img;
  // Felt is usually green/dark; card face is bright — try several thresholds
  let mean = 0;
  let n = 0;
  for (let i = 0; i < data.length; i += 16) {
    mean += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    n++;
  }
  mean /= n || 1;

  const candidates = [
    Math.min(205, mean + 28),
    Math.min(210, mean + 40),
    Math.min(190, mean + 18),
    145,
  ];

  let best: {
    minX: number;
    minY: number;
    maxX: number;
    maxY: number;
    score: number;
  } | null = null;

  const step = Math.max(1, Math.floor(Math.min(w, h) / 80));

  for (const thr of candidates) {
    let minX = w;
    let minY = h;
    let maxX = 0;
    let maxY = 0;
    let count = 0;
    for (let y = 0; y < h; y += step) {
      for (let x = 0; x < w; x += step) {
        const i = (y * w + x) * 4;
        const L = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        // Prefer bright non-green (felt rejection)
        const g = data[i + 1];
        const r = data[i];
        const b = data[i + 2];
        const greenish = g > r + 18 && g > b + 10;
        if (L < thr || greenish) continue;
        count++;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }

    const cells = (w / step) * (h / step);
    const frac = count / cells;
    if (frac < 0.06 || frac > 0.82 || maxX <= minX || maxY <= minY) continue;

    const bw = maxX - minX;
    const bh = maxY - minY;
    const aspect = bw / Math.max(1, bh);
    if (aspect < 0.35 || aspect > 2.8) continue;
    const bboxFrac = (bw * bh) / (w * h);
    if (bboxFrac < 0.08 || bboxFrac > 0.95) continue;

    // Prefer card-like aspect (~0.65–0.75 portrait or inverse) + moderate cover
    const aspectScore =
      Math.min(aspect, 1 / aspect) > 0.55 && Math.min(aspect, 1 / aspect) < 0.85
        ? 1.2
        : 0.85;
    const coverScore = bboxFrac > 0.12 && bboxFrac < 0.7 ? 1.15 : 0.9;
    const score = frac * aspectScore * coverScore;

    if (!best || score > best.score) {
      best = { minX, minY, maxX, maxY, score };
    }
  }

  if (!best) return null;

  let { minX, minY, maxX, maxY } = best;
  const bw = maxX - minX;
  const bh = maxY - minY;
  const pad = Math.round(Math.min(bw, bh) * 0.05);
  minX = Math.max(0, minX - pad);
  minY = Math.max(0, minY - pad);
  maxX = Math.min(w - 1, maxX + pad);
  maxY = Math.min(h - 1, maxY + pad);

  return [
    { x: minX, y: minY },
    { x: maxX, y: minY },
    { x: maxX, y: maxY },
    { x: minX, y: maxY },
  ];
}

function makeImageData(w: number, h: number): ImageData {
  const data = new Uint8ClampedArray(w * h * 4);
  if (typeof ImageData !== 'undefined') {
    try {
      return new ImageData(data, w, h);
    } catch {
      /* fall through */
    }
  }
  return { data, width: w, height: h, colorSpace: 'srgb' } as ImageData;
}

function resizeRgba(img: ImageData, tw: number, th: number): ImageData {
  return resizeRgbaBilinear(img, tw, th);
}

/** Bilinear resize — sharper than nearest for Gemini / local index. */
function resizeRgbaBilinear(img: ImageData, tw: number, th: number): ImageData {
  const out = makeImageData(tw, th);
  const xRatio = (img.width - 1) / Math.max(1, tw - 1);
  const yRatio = (img.height - 1) / Math.max(1, th - 1);
  for (let y = 0; y < th; y++) {
    const sy = y * yRatio;
    const y0 = Math.floor(sy);
    const y1 = Math.min(img.height - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < tw; x++) {
      const sx = x * xRatio;
      const x0 = Math.floor(sx);
      const x1 = Math.min(img.width - 1, x0 + 1);
      const fx = sx - x0;
      const di = (y * tw + x) * 4;
      for (let c = 0; c < 3; c++) {
        const v00 = img.data[(y0 * img.width + x0) * 4 + c];
        const v10 = img.data[(y0 * img.width + x1) * 4 + c];
        const v01 = img.data[(y1 * img.width + x0) * 4 + c];
        const v11 = img.data[(y1 * img.width + x1) * 4 + c];
        const v0 = v00 * (1 - fx) + v10 * fx;
        const v1 = v01 * (1 - fx) + v11 * fx;
        out.data[di + c] = Math.round(v0 * (1 - fy) + v1 * fy);
      }
      out.data[di + 3] = 255;
    }
  }
  return out;
}

/** Weighted multi-frame vote — never invent; reject ambiguous splits. */
export class IdentificationStabilizer {
  private votes = new Map<
    string,
    Array<{ code: string; confidence: number; sharp: number }>
  >();
  private committed = new Map<string, string>();

  constructor(
    private needHits = 2,
    private minConfidence = 0.58,
    /** Instant accept only above this */
    private instantConfidence = 0.9,
  ) {}

  reset(zone?: string): void {
    if (zone) {
      this.votes.delete(zone);
      this.committed.delete(zone);
    } else {
      this.votes.clear();
      this.committed.clear();
    }
  }

  /**
   * Push one reading. Returns committed code when stable & unambiguous.
   */
  push(
    zone: string,
    result: CardIdResult,
    sharpness = 1,
  ): { committed: boolean; code: string | null; confidence: number } {
    if (result.status !== 'identified' || !result.code) {
      return { committed: false, code: null, confidence: result.confidence };
    }
    if (result.confidence < this.minConfidence) {
      return { committed: false, code: null, confidence: result.confidence };
    }

    const already = this.committed.get(zone);
    if (already === result.code) {
      return { committed: true, code: already, confidence: result.confidence };
    }

    const list = this.votes.get(zone) ?? [];
    list.push({
      code: result.code,
      confidence: result.confidence,
      sharp: sharpness,
    });
    if (list.length > 6) list.shift();
    this.votes.set(zone, list);

    // Weighted score: confidence * (0.7 + 0.3 * normalized sharpness)
    const scores = new Map<string, { score: number; n: number; conf: number }>();
    let maxSharp = 0.001;
    for (const v of list) maxSharp = Math.max(maxSharp, v.sharp);
    for (const v of list) {
      const w = v.confidence * (0.7 + 0.3 * (v.sharp / maxSharp));
      const cur = scores.get(v.code) ?? { score: 0, n: 0, conf: 0 };
      cur.score += w;
      cur.n += 1;
      cur.conf = Math.max(cur.conf, v.confidence);
      scores.set(v.code, cur);
    }

    const ranked = [...scores.entries()].sort((a, b) => b[1].score - a[1].score);
    const best = ranked[0];
    const second = ranked[1];

    if (!best) {
      return { committed: false, code: null, confidence: result.confidence };
    }

    // Ambiguous: two different cards with close weighted scores → wait
    if (
      second &&
      best[0] !== second[0] &&
      second[1].score > best[1].score * 0.72 &&
      best[1].n < 3
    ) {
      return { committed: false, code: null, confidence: best[1].conf };
    }

    if (best[1].n >= this.needHits && best[1].conf >= this.minConfidence) {
      this.committed.set(zone, best[0]);
      this.votes.set(zone, []);
      return { committed: true, code: best[0], confidence: best[1].conf };
    }

    // Single very high-confidence + sharp reading
    if (result.confidence >= this.instantConfidence && sharpness >= maxSharp * 0.85) {
      this.committed.set(zone, result.code);
      this.votes.set(zone, []);
      return { committed: true, code: result.code, confidence: result.confidence };
    }

    return { committed: false, code: null, confidence: result.confidence };
  }

  /** Finalize best vote after burst of samples (may still return null if unclear). */
  finalize(zone: string): { committed: boolean; code: string | null; confidence: number } {
    const already = this.committed.get(zone);
    if (already) return { committed: true, code: already, confidence: 1 };

    const list = this.votes.get(zone) ?? [];
    if (!list.length) return { committed: false, code: null, confidence: 0 };

    const scores = new Map<string, { score: number; n: number; conf: number }>();
    for (const v of list) {
      const cur = scores.get(v.code) ?? { score: 0, n: 0, conf: 0 };
      cur.score += v.confidence * (0.7 + 0.3 * Math.min(1, v.sharp));
      cur.n += 1;
      cur.conf = Math.max(cur.conf, v.confidence);
      scores.set(v.code, cur);
    }
    const ranked = [...scores.entries()].sort((a, b) => b[1].score - a[1].score);
    const best = ranked[0];
    const second = ranked[1];
    if (!best || best[1].conf < this.minConfidence) {
      return { committed: false, code: null, confidence: best?.[1].conf ?? 0 };
    }
    if (second && second[1].score > best[1].score * 0.75 && best[1].n < 2) {
      return { committed: false, code: null, confidence: best[1].conf };
    }
    if (best[1].n >= 2 || best[1].conf >= this.instantConfidence) {
      this.committed.set(zone, best[0]);
      this.votes.set(zone, []);
      return { committed: true, code: best[0], confidence: best[1].conf };
    }
    return { committed: false, code: null, confidence: best[1].conf };
  }

  clearCommitted(zone: string): void {
    this.committed.delete(zone);
    this.votes.delete(zone);
  }
}

/** Laplacian-ish sharpness proxy (higher = sharper). */
export function imageSharpness(img: ImageData): number {
  const { data, width: w, height: h } = img;
  let sum = 0;
  let n = 0;
  const step = Math.max(1, Math.floor(Math.min(w, h) / 48));
  for (let y = step; y < h - step; y += step) {
    for (let x = step; x < w - step; x += step) {
      const i = (y * w + x) * 4;
      const L = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      const iL = ((y * w + (x - step)) * 4);
      const iR = ((y * w + (x + step)) * 4);
      const iU = (((y - step) * w + x) * 4);
      const iD = (((y + step) * w + x) * 4);
      const lL = 0.299 * data[iL] + 0.587 * data[iL + 1] + 0.114 * data[iL + 2];
      const lR = 0.299 * data[iR] + 0.587 * data[iR + 1] + 0.114 * data[iR + 2];
      const lU = 0.299 * data[iU] + 0.587 * data[iU + 1] + 0.114 * data[iU + 2];
      const lD = 0.299 * data[iD] + 0.587 * data[iD + 1] + 0.114 * data[iD + 2];
      const lap = Math.abs(4 * L - lL - lR - lU - lD);
      sum += lap;
      n++;
    }
  }
  return n ? sum / n : 0;
}

/** Encode ImageData to JPEG base64 for optional Gemini card-crop fallback. */
export function imageDataToJpegBase64(img: ImageData, quality = 0.92): string | null {
  return imageDataToHqJpegBase64(img, quality, 0);
}

/**
 * HQ JPEG for Gemini: optional upscale of short crops, high-quality smoothing.
 * Always encodes the CARD crop only — never the full camera frame.
 */
export function imageDataToHqJpegBase64(
  img: ImageData,
  quality = 0.95,
  minLongSide = 480,
): string | null {
  if (typeof document === 'undefined') return null;
  const long = Math.max(img.width, img.height);
  const scale =
    minLongSide > 0 && long < minLongSide ? minLongSide / long : 1;
  const tw = Math.max(64, Math.round(img.width * scale));
  const th = Math.max(64, Math.round(img.height * scale));

  const c = document.createElement('canvas');
  c.width = tw;
  c.height = th;
  const ctx = c.getContext('2d');
  if (!ctx) return null;

  if (scale === 1 && tw === img.width && th === img.height) {
    ctx.putImageData(img, 0, 0);
  } else {
    const src = document.createElement('canvas');
    src.width = img.width;
    src.height = img.height;
    const sctx = src.getContext('2d');
    if (!sctx) return null;
    sctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.filter = 'contrast(1.1) saturate(1.08)';
    ctx.drawImage(src, 0, 0, tw, th);
    ctx.filter = 'none';
  }

  const dataUrl = c.toDataURL('image/jpeg', quality);
  return dataUrl.replace(/^data:image\/jpeg;base64,/, '');
}
