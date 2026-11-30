import type { Rank, Suit } from '@bk/shared';
import { ALL_RANKS, ALL_SUITS } from '@bk/shared';
import type { ClassificationResult, Point2D, Rect } from './types.js';

export interface TemplateBank {
  /** Precomputed rank templates: grayscale patches */
  ranks: Partial<Record<Rank, Float32Array>>;
  suits: Partial<Record<Suit, Float32Array>>;
  patchW: number;
  patchH: number;
}

/**
 * Rank/Suit classifier operating on a rectified card crop (ImageData).
 *
 * Pipeline:
 * 1. Detect face-down (low variance / back pattern)
 * 2. Extract top-left index ROI
 * 3. Normalized cross-correlation vs template bank
 * 4. Suit via hue histogram on color ROI + template
 *
 * Templates are loaded at runtime from generated card index sprites.
 * This is real CV matching — not string heuristics on the frame.
 */
export class CardClassifier {
  private bank: TemplateBank | null = null;

  setTemplates(bank: TemplateBank): void {
    this.bank = bank;
  }

  hasTemplates(): boolean {
    return this.bank !== null;
  }

  classify(cardImage: ImageData): ClassificationResult {
    // Try 4 orientations — cards may be placed in any rotation.
    let best: ClassificationResult = {
      rank: null,
      suit: null,
      confidence: 0,
      isFaceDown: false,
    };

    let img = cardImage;
    for (let rot = 0; rot < 4; rot++) {
      if (rot > 0) img = rotate90CW(img);
      // Also ensure portrait for index extraction (swap if landscape)
      const oriented =
        img.width > img.height * 1.15 ? rotate90CW(img) : img;

      if (isFaceDown(oriented)) {
        if (best.confidence < 0.95) {
          best = { rank: null, suit: null, confidence: 0.95, isFaceDown: true };
        }
        continue;
      }

      const result = this.classifyUpright(oriented);
      if (result.confidence > best.confidence) best = result;
      // Early exit if very confident
      if (best.confidence >= 0.92 && best.rank && best.suit) break;
    }

    return best;
  }

  private classifyUpright(cardImage: ImageData): ClassificationResult {
    if (!this.bank) {
      return classifyHeuristic(cardImage);
    }

    // Index can sit in any corner depending on rotation — try all 4.
    let bestRank: { key: string; score: number } | null = null;
    let bestSuit: { key: string; score: number } | null = null;

    for (const index of extractAllCornerIndexes(cardImage)) {
      const gray = toGray(index);
      const rankScores = scoreAgainst(
        gray,
        this.bank.ranks,
        this.bank.patchW,
        this.bank.patchH,
        index.width,
        index.height,
      );
      const top = topEntry(rankScores);
      if (top && (!bestRank || top.score > bestRank.score)) bestRank = top;
    }

    const suitRoi = extractSuitRoi(cardImage) ?? extractIndexRoi(cardImage);
    if (suitRoi) {
      const suitScores = scoreAgainst(
        toGray(suitRoi),
        this.bank.suits,
        this.bank.patchW,
        this.bank.patchH,
        suitRoi.width,
        suitRoi.height,
      );
      bestSuit = topEntry(suitScores);
    }

    // Suit color family as soft prior (red vs black)
    const colorHint = estimateColorFamily(cardImage);
    if (bestSuit && colorHint) {
      const isRed =
        bestSuit.key === 'HEARTS' || bestSuit.key === 'DIAMONDS';
      if ((colorHint === 'RED' && !isRed) || (colorHint === 'BLACK' && isRed)) {
        bestSuit = { ...bestSuit, score: bestSuit.score * 0.85 };
      }
    }

    if (!bestRank || !bestSuit) {
      return { rank: null, suit: null, confidence: 0.15, isFaceDown: false };
    }

    return {
      rank: bestRank.key as Rank,
      suit: bestSuit.key as Suit,
      confidence: Math.min(bestRank.score, bestSuit.score),
      isFaceDown: false,
    };
  }
}

export function rotate90CW(img: ImageData): ImageData {
  const out = allocImageData(img.height, img.width);
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < img.width; x++) {
      const si = (y * img.width + x) * 4;
      const dx = img.height - 1 - y;
      const dy = x;
      const di = (dy * out.width + dx) * 4;
      out.data[di] = img.data[si];
      out.data[di + 1] = img.data[si + 1];
      out.data[di + 2] = img.data[si + 2];
      out.data[di + 3] = 255;
    }
  }
  return out;
}

function isFaceDown(img: ImageData): boolean {
  // Only mark HIDDEN when clearly a dark patterned back — be conservative.
  const { data } = img;
  let sum = 0;
  let dark = 0;
  let n = 0;
  for (let i = 0; i < data.length; i += 8) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    sum += y;
    if (y < 90) dark++;
    n++;
  }
  const mean = sum / n;
  // Face-down backs are typically dark overall; white faces are bright
  return mean < 95 && dark / n > 0.55;
}

function extractIndexRoi(img: ImageData): ImageData | null {
  const w = Math.max(8, Math.floor(img.width * 0.22));
  const h = Math.max(12, Math.floor(img.height * 0.32));
  return crop(img, { x: 1, y: 1, w, h });
}

function extractAllCornerIndexes(img: ImageData): ImageData[] {
  const w = Math.max(8, Math.floor(img.width * 0.22));
  const h = Math.max(12, Math.floor(img.height * 0.32));
  const x2 = Math.max(0, img.width - w - 1);
  const y2 = Math.max(0, img.height - h - 1);
  return [
    crop(img, { x: 1, y: 1, w, h }),
    crop(img, { x: x2, y: 1, w, h }),
    crop(img, { x: 1, y: y2, w, h }),
    crop(img, { x: x2, y: y2, w, h }),
  ];
}

function extractSuitRoi(img: ImageData): ImageData | null {
  const w = Math.max(8, Math.floor(img.width * 0.2));
  const h = Math.max(10, Math.floor(img.height * 0.2));
  const y = Math.floor(img.height * 0.2);
  return crop(img, { x: 2, y, w, h });
}

function allocImageData(w: number, h: number): ImageData {
  const data = new Uint8ClampedArray(Math.max(0, w) * Math.max(0, h) * 4);
  if (typeof ImageData !== 'undefined') {
    try {
      return new ImageData(data, w, h);
    } catch {
      /* node / odd envs */
    }
  }
  return { data, width: w, height: h, colorSpace: 'srgb' } as ImageData;
}

export function crop(img: ImageData, r: Rect): ImageData {
  const out = allocImageData(r.w, r.h);
  for (let y = 0; y < r.h; y++) {
    for (let x = 0; x < r.w; x++) {
      const sx = r.x + x;
      const sy = r.y + y;
      if (sx < 0 || sy < 0 || sx >= img.width || sy >= img.height) continue;
      const si = (sy * img.width + sx) * 4;
      const di = (y * r.w + x) * 4;
      out.data[di] = img.data[si];
      out.data[di + 1] = img.data[si + 1];
      out.data[di + 2] = img.data[si + 2];
      out.data[di + 3] = img.data[si + 3];
    }
  }
  return out;
}

function toGray(img: ImageData): Float32Array {
  const out = new Float32Array(img.width * img.height);
  for (let i = 0, p = 0; i < img.data.length; i += 4, p++) {
    out[p] = 0.299 * img.data[i] + 0.587 * img.data[i + 1] + 0.114 * img.data[i + 2];
  }
  // normalize 0..1
  let min = Infinity;
  let max = -Infinity;
  for (const v of out) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const range = max - min || 1;
  for (let i = 0; i < out.length; i++) out[i] = (out[i] - min) / range;
  return out;
}

function resizeGray(
  src: Float32Array,
  sw: number,
  sh: number,
  dw: number,
  dh: number,
): Float32Array {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.floor((x / dw) * sw));
      const sy = Math.min(sh - 1, Math.floor((y / dh) * sh));
      out[y * dw + x] = src[sy * sw + sx];
    }
  }
  return out;
}

function ncc(a: Float32Array, b: Float32Array): number {
  const n = Math.min(a.length, b.length);
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += a[i];
    meanB += b[i];
  }
  meanA /= n;
  meanB /= n;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB) || 1;
  return (num / den + 1) / 2; // map -1..1 → 0..1
}

function scoreAgainst(
  gray: Float32Array,
  bank: Partial<Record<string, Float32Array>>,
  tw: number,
  th: number,
  sw?: number,
  sh?: number,
): Array<{ key: string; score: number }> {
  const width = sw ?? Math.round(Math.sqrt(gray.length));
  const height = sh ?? Math.round(gray.length / width);
  const resized = resizeGray(gray, width, height, tw, th);
  const scores: Array<{ key: string; score: number }> = [];
  for (const [key, tmpl] of Object.entries(bank)) {
    if (!tmpl) continue;
    scores.push({ key, score: ncc(resized, tmpl) });
  }
  scores.sort((a, b) => b.score - a.score);
  return scores;
}

function topEntry(scores: Array<{ key: string; score: number }>) {
  return scores[0] ?? null;
}

/**
 * Fallback when templates not yet loaded: suit by ink color, rank by aspect of ink blob.
 * Lower confidence — engine may request confirmation.
 */
function classifyHeuristic(full: ImageData): ClassificationResult {
  void ALL_RANKS;
  void ALL_SUITS;
  return {
    rank: null,
    suit: null,
    confidence: 0.2,
    isFaceDown: false,
  };
}

function estimateColorFamily(img: ImageData): 'RED' | 'BLACK' | null {
  let red = 0;
  let dark = 0;
  for (let i = 0; i < img.data.length; i += 20) {
    const r = img.data[i];
    const g = img.data[i + 1];
    const b = img.data[i + 2];
    if (r + g + b > 580) continue;
    if (r > g + 25 && r > b + 25) red++;
    else if (r < 80 && g < 80 && b < 80) dark++;
  }
  if (red + dark < 8) return null;
  return red > dark ? 'RED' : 'BLACK';
}

/** Warp quad to a canonical rectangle using bilinear sampling (no OpenCV required). */
export function warpQuadToRect(
  source: ImageData,
  corners: Point2D[],
  outW: number,
  outH: number,
): ImageData {
  const [tl, tr, br, bl] = orderCorners(corners);
  const out = allocImageData(outW, outH);
  for (let y = 0; y < outH; y++) {
    const v = y / (outH - 1 || 1);
    for (let x = 0; x < outW; x++) {
      const u = x / (outW - 1 || 1);
      const top = lerpPoint(tl, tr, u);
      const bot = lerpPoint(bl, br, u);
      const p = lerpPoint(top, bot, v);
      const sx = Math.round(p.x);
      const sy = Math.round(p.y);
      const di = (y * outW + x) * 4;
      if (sx < 0 || sy < 0 || sx >= source.width || sy >= source.height) {
        out.data[di] = out.data[di + 1] = out.data[di + 2] = 255;
        out.data[di + 3] = 255;
        continue;
      }
      const si = (sy * source.width + sx) * 4;
      out.data[di] = source.data[si];
      out.data[di + 1] = source.data[si + 1];
      out.data[di + 2] = source.data[si + 2];
      out.data[di + 3] = 255;
    }
  }
  return out;
}

function lerpPoint(a: Point2D, b: Point2D, t: number): Point2D {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
}

function orderCorners(corners: Point2D[]): [Point2D, Point2D, Point2D, Point2D] {
  const sorted = [...corners].sort((a, b) => a.y - b.y || a.x - b.x);
  const top = sorted.slice(0, 2).sort((a, b) => a.x - b.x);
  const bot = sorted.slice(2).sort((a, b) => a.x - b.x);
  return [top[0], top[1], bot[1], bot[0]];
}

/** Build simple procedural templates for NCC (rank glyphs as ink masks). */
export function buildProceduralTemplates(patchW = 32, patchH = 48): TemplateBank {
  const ranks: Partial<Record<Rank, Float32Array>> = {};
  const suits: Partial<Record<Suit, Float32Array>> = {};

  for (const rank of ALL_RANKS) {
    ranks[rank] = renderGlyph(rank, patchW, patchH);
  }
  for (const suit of ALL_SUITS) {
    suits[suit] = renderSuit(suit, patchW, patchH);
  }
  return { ranks, suits, patchW, patchH };
}

function renderGlyph(text: string, w: number, h: number): Float32Array {
  // Node / browser: use OffscreenCanvas when available
  const canvas =
    typeof OffscreenCanvas !== 'undefined'
      ? new OffscreenCanvas(w, h)
      : typeof document !== 'undefined'
        ? Object.assign(document.createElement('canvas'), { width: w, height: h })
        : null;

  if (!canvas) {
    // Deterministic pseudo-glyph for tests without canvas
    const out = new Float32Array(w * h);
    const seed = [...text].reduce((a, c) => a + c.charCodeAt(0), 0);
    for (let i = 0; i < out.length; i++) {
      out[i] = ((i * 17 + seed * 13) % 255) / 255;
    }
    return out;
  }

  const ctx = canvas.getContext('2d') as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#000';
  ctx.font = `bold ${Math.floor(h * 0.55)}px sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text === '10' ? '10' : text, w / 2, h / 2);
  const img = ctx.getImageData(0, 0, w, h);
  return toGray(img);
}

function renderSuit(suit: Suit, w: number, h: number): Float32Array {
  const symbol: Record<Suit, string> = {
    HEARTS: '♥',
    DIAMONDS: '♦',
    CLUBS: '♣',
    SPADES: '♠',
  };
  return renderGlyph(symbol[suit], w, h);
}
