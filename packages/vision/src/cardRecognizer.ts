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

  constructor(minConfidence = 0.52) {
    this.minConfidence = minConfidence;
    this.classifier.setTemplates(buildProceduralTemplates(28, 42));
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

/** Soft contrast stretch + mild upscale for index readability */
export function enhanceCardImage(img: ImageData): ImageData {
  const targetH = Math.max(img.height, 280);
  const scale = targetH / img.height;
  const tw = Math.max(80, Math.round(img.width * scale));
  const th = Math.max(120, Math.round(img.height * scale));
  const scaled = resizeRgba(img, tw, th);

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
 * From a zone ROI ImageData: find the brightest card-like blob and
 * return a rectified portrait crop. Falls back to inset full ROI.
 */
export function extractRectifiedCard(zoneImg: ImageData): ImageData {
  const inset = Math.max(
    4,
    Math.round(Math.min(zoneImg.width, zoneImg.height) * 0.08),
  );
  const work = crop(zoneImg, {
    x: inset,
    y: inset,
    w: Math.max(8, zoneImg.width - inset * 2),
    h: Math.max(8, zoneImg.height - inset * 2),
  });

  const blob = findCardBlobQuad(work);
  if (blob && blob.length === 4) {
    const warped = warpQuadToRect(work, blob, 200, 280);
    return enhanceCardImage(warped);
  }
  return enhanceCardImage(work);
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
  // Felt is usually green/dark; card face is bright — threshold relative to mean
  let mean = 0;
  let n = 0;
  for (let i = 0; i < data.length; i += 16) {
    mean += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    n++;
  }
  mean /= n || 1;
  const thr = Math.min(200, mean + 35);

  let minX = w;
  let minY = h;
  let maxX = 0;
  let maxY = 0;
  let count = 0;
  const step = Math.max(1, Math.floor(Math.min(w, h) / 64));
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const i = (y * w + x) * 4;
      const L = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      if (L < thr) continue;
      count++;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
  }

  const frac = count / ((w / step) * (h / step));
  if (frac < 0.08 || frac > 0.85 || maxX <= minX || maxY <= minY) return null;

  const bw = maxX - minX;
  const bh = maxY - minY;
  const aspect = bw / Math.max(1, bh);
  if (aspect < 0.35 || aspect > 2.8) return null;
  if ((bw * bh) / (w * h) < 0.1) return null;

  // Pad slightly inside bbox
  const pad = Math.round(Math.min(bw, bh) * 0.04);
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
  const out = makeImageData(tw, th);
  for (let y = 0; y < th; y++) {
    for (let x = 0; x < tw; x++) {
      const sx = Math.min(img.width - 1, Math.floor((x / tw) * img.width));
      const sy = Math.min(img.height - 1, Math.floor((y / th) * img.height));
      const si = (sy * img.width + sx) * 4;
      const di = (y * tw + x) * 4;
      out.data[di] = img.data[si];
      out.data[di + 1] = img.data[si + 1];
      out.data[di + 2] = img.data[si + 2];
      out.data[di + 3] = 255;
    }
  }
  return out;
}

/** Majority vote over recent readings — never invent. */
export class IdentificationStabilizer {
  private votes = new Map<string, Array<{ code: string; confidence: number }>>();
  private committed = new Map<string, string>();

  constructor(
    private needHits = 2,
    private minConfidence = 0.52,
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
   * Push one reading. Returns committed code when stable, else null.
   */
  push(
    zone: string,
    result: CardIdResult,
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
    list.push({ code: result.code, confidence: result.confidence });
    if (list.length > 5) list.shift();
    this.votes.set(zone, list);

    const counts = new Map<string, { n: number; conf: number }>();
    for (const v of list) {
      const cur = counts.get(v.code) ?? { n: 0, conf: 0 };
      cur.n += 1;
      cur.conf = Math.max(cur.conf, v.confidence);
      counts.set(v.code, cur);
    }

    let best: { code: string; n: number; conf: number } | null = null;
    for (const [code, v] of counts) {
      if (!best || v.n > best.n || (v.n === best.n && v.conf > best.conf)) {
        best = { code, n: v.n, conf: v.conf };
      }
    }

    if (best && best.n >= this.needHits) {
      this.committed.set(zone, best.code);
      this.votes.set(zone, []);
      return { committed: true, code: best.code, confidence: best.conf };
    }

    // Single very high confidence reading can commit immediately
    if (result.confidence >= 0.88) {
      this.committed.set(zone, result.code);
      this.votes.set(zone, []);
      return { committed: true, code: result.code, confidence: result.confidence };
    }

    return { committed: false, code: null, confidence: result.confidence };
  }

  clearCommitted(zone: string): void {
    this.committed.delete(zone);
    this.votes.delete(zone);
  }
}
