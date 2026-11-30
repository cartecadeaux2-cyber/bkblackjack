import type { Rank, Suit, ZoneId } from '@bk/shared';
import type { DetectionCandidate, Rect } from '@bk/vision';

const CLASS_NAMES = [
  '10C', '10D', '10H', '10S',
  '2C', '2D', '2H', '2S',
  '3C', '3D', '3H', '3S',
  '4C', '4D', '4H', '4S',
  '5C', '5D', '5H', '5S',
  '6C', '6D', '6H', '6S',
  '7C', '7D', '7H', '7S',
  '8C', '8D', '8H', '8S',
  '9C', '9D', '9H', '9S',
  'AC', 'AD', 'AH', 'AS',
  'JC', 'JD', 'JH', 'JS',
  'KC', 'KD', 'KH', 'KS',
  'QC', 'QD', 'QH', 'QS',
] as const;

const SUIT_MAP: Record<string, Suit> = {
  C: 'CLUBS',
  D: 'DIAMONDS',
  H: 'HEARTS',
  S: 'SPADES',
};

const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

export interface YoloCardHit {
  bbox: Rect;
  rank: Rank;
  suit: Suit;
  label: string;
  confidence: number;
  zone: ZoneId | null;
  candidate: DetectionCandidate;
}

export interface YoloDetectDebug {
  model: string;
  inputSize: number;
  frameMeanLuma: number;
  frameOk: boolean;
  rois: number;
  inferenceMs: number;
  rawMaxScore: number;
  hitsBeforeNms: number;
  hits: number;
  confThr: number;
  error?: string;
  perRoi: Array<{
    zone: string;
    meanLuma: number;
    maxScore: number;
    hits: number;
  }>;
}

type OrtModule = typeof import('onnxruntime-web');

/**
 * YOLOv8n playing-cards (index corners). Must run on ZONE CROPS — full-table
 * frames shrink cards too small for this model (verified: crop works, full fails).
 */
export class YoloCardModel {
  private ort: OrtModule | null = null;
  private session: import('onnxruntime-web').InferenceSession | null = null;
  private loading: Promise<void> | null = null;
  private readonly inputSize = 320;
  private confThr: number;
  private readonly iouThr: number;
  private lastDebug: YoloDetectDebug | null = null;
  readonly modelPath = '/models/playing-cards.onnx';

  constructor(opts?: { confThr?: number; iouThr?: number }) {
    // Slightly higher than raw training floor — fewer false positives on felt
    this.confThr = opts?.confThr ?? 0.22;
    this.iouThr = opts?.iouThr ?? 0.45;
  }

  get ready(): boolean {
    return !!this.session;
  }

  getLastDebug(): YoloDetectDebug | null {
    return this.lastDebug;
  }

  setConfThr(v: number): void {
    this.confThr = v;
  }

  private epUsed = 'wasm';

  get executionProvider(): string {
    return this.epUsed;
  }

  async load(modelUrl = this.modelPath): Promise<void> {
    if (this.session) return;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      const ort = await import('onnxruntime-web');
      this.ort = ort;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.wasmPaths = ORT_CDN;

      // Prefer GPU on desktop; Safari/iOS often lands on wasm (still OK on zone crops)
      const providers: string[][] = [
        ['webgpu', 'wasm'],
        ['webgl', 'wasm'],
        ['wasm'],
      ];
      let lastErr: unknown;
      for (const eps of providers) {
        try {
          this.session = await ort.InferenceSession.create(modelUrl, {
            executionProviders: eps,
            graphOptimizationLevel: 'all',
          });
          this.epUsed = eps[0];
          lastErr = undefined;
          break;
        } catch (e) {
          lastErr = e;
          this.session = null;
        }
      }
      if (!this.session) {
        throw lastErr instanceof Error
          ? lastErr
          : new Error('ONNX session create failed');
      }
    })();
    try {
      await this.loading;
    } finally {
      this.loading = null;
    }
  }

  /**
   * Tight crop around one card bbox → letterbox 320 → YOLO.
   * Improves rank read (8/9 etc.) without changing zone calibrations.
   */
  async refineCardCrop(
    frame: ImageData,
    bbox: Rect,
    zone: ZoneId,
  ): Promise<YoloCardHit | null> {
    if (!this.session || !this.ort) return null;
    const pad = Math.max(10, Math.round(Math.min(bbox.w, bbox.h) * 0.22));
    // Slight extra top-left for index corner of playing cards
    const roi = clampRect(
      {
        x: bbox.x - pad * 1.15,
        y: bbox.y - pad * 1.25,
        w: bbox.w + pad * 2.2,
        h: bbox.h + pad * 2.3,
      },
      frame.width,
      frame.height,
    );
    if (roi.w < 16 || roi.h < 16) return null;
    try {
      const crop = cropImageData(frame, roi);
      const { tensor, scale, padX, padY } = letterboxToTensor(
        this.ort,
        crop,
        this.inputSize,
      );
      const inputName = this.session.inputNames[0];
      const out = await this.session.run({ [inputName]: tensor });
      const outName = this.session.outputNames[0];
      const data = out[outName].data as Float32Array;
      const dims = out[outName].dims;
      const { hits } = parseYoloV8(
        data,
        dims,
        Math.max(0.18, this.confThr * 0.85),
        crop.width,
        crop.height,
        scale,
        padX,
        padY,
        zone,
        roi,
      );
      if (!hits.length) return null;
      const kept = nmsHits(hits, this.iouThr);
      kept.sort((a, b) => b.confidence - a.confidence);
      return kept[0] ?? null;
    } catch {
      return null;
    }
  }

  /**
   * Run YOLO on each zone ROI (letterboxed to 320), map boxes back to frame.
   */
  async detectZones(
    frame: ImageData,
    zones: Array<{ zone: ZoneId; rect: Rect }>,
  ): Promise<YoloCardHit[]> {
    const t0 = performance.now();
    const frameMean = meanLuma(frame, {
      x: 0,
      y: 0,
      w: frame.width,
      h: frame.height,
    });
    const debug: YoloDetectDebug = {
      model: this.modelPath,
      inputSize: this.inputSize,
      frameMeanLuma: frameMean,
      frameOk: frameMean > 4,
      rois: zones.length,
      inferenceMs: 0,
      rawMaxScore: 0,
      hitsBeforeNms: 0,
      hits: 0,
      confThr: this.confThr,
      perRoi: [],
    };

    if (!this.session || !this.ort) {
      debug.error = 'session not ready';
      this.lastDebug = debug;
      return [];
    }
    if (!debug.frameOk) {
      debug.error = 'FRAME NOIR';
      this.lastDebug = debug;
      return [];
    }

    const all: YoloCardHit[] = [];
    try {
      for (const { zone, rect } of zones) {
        // P1/P2/P3: unchanged single padded crop.
        // DEALER only: overlapping tiles so the FULL calibrated ROI is scanned
        // at usable scale (wide banque letterbox was shrinking edge cards).
        const rois = zoneInferenceRois(zone, rect, frame.width, frame.height);
        let zoneHits = 0;
        let zoneMax = 0;
        let zoneLuma = 0;
        let lumaN = 0;
        for (const roi of rois) {
          if (roi.w < 16 || roi.h < 16) continue;
          const crop = cropImageData(frame, roi);
          const roiMean = meanLuma(crop, {
            x: 0,
            y: 0,
            w: crop.width,
            h: crop.height,
          });
          zoneLuma += roiMean;
          lumaN += 1;
          const { tensor, scale, padX, padY } = letterboxToTensor(
            this.ort,
            crop,
            this.inputSize,
          );
          const inputName = this.session.inputNames[0];
          const out = await this.session.run({ [inputName]: tensor });
          const outName = this.session.outputNames[0];
          const data = out[outName].data as Float32Array;
          const dims = out[outName].dims;
          const { hits, maxScore, rawCount } = parseYoloV8(
            data,
            dims,
            this.confThr,
            crop.width,
            crop.height,
            scale,
            padX,
            padY,
            zone,
            roi,
          );
          zoneMax = Math.max(zoneMax, maxScore);
          zoneHits += hits.length;
          debug.rawMaxScore = Math.max(debug.rawMaxScore, maxScore);
          debug.hitsBeforeNms += rawCount;
          all.push(...hits);
        }
        debug.perRoi.push({
          zone,
          meanLuma: Math.round((lumaN ? zoneLuma / lumaN : 0) * 10) / 10,
          maxScore: Math.round(zoneMax * 1000) / 1000,
          hits: zoneHits,
        });
      }
    } catch (e) {
      debug.error = e instanceof Error ? e.message : String(e);
      this.lastDebug = debug;
      return [];
    }

    const kept = nmsHits(all, this.iouThr);
    debug.hits = kept.length;
    debug.inferenceMs = Math.round(performance.now() - t0);
    this.lastDebug = debug;
    return kept;
  }
}

function meanLuma(frame: ImageData, roi: Rect): number {
  const x0 = Math.max(0, Math.floor(roi.x));
  const y0 = Math.max(0, Math.floor(roi.y));
  const x1 = Math.min(frame.width, Math.ceil(roi.x + roi.w));
  const y1 = Math.min(frame.height, Math.ceil(roi.y + roi.h));
  let sum = 0;
  let n = 0;
  const step = Math.max(1, Math.floor(Math.max(x1 - x0, y1 - y0) / 32));
  for (let y = y0; y < y1; y += step) {
    for (let x = x0; x < x1; x += step) {
      const i = (y * frame.width + x) * 4;
      sum += 0.299 * frame.data[i] + 0.587 * frame.data[i + 1] + 0.114 * frame.data[i + 2];
      n++;
    }
  }
  return n ? sum / n : 0;
}

function clampRect(r: Rect, w: number, h: number): Rect {
  const x = Math.max(0, Math.floor(r.x));
  const y = Math.max(0, Math.floor(r.y));
  const x2 = Math.min(w, Math.ceil(r.x + r.w));
  const y2 = Math.min(h, Math.ceil(r.y + r.h));
  return { x, y, w: Math.max(0, x2 - x), h: Math.max(0, y2 - y) };
}

/** Same edge pad as before — used for P1/P2/P3 and compact banque. */
function paddedZoneRoi(rect: Rect, frameW: number, frameH: number): Rect {
  const edgePadX = Math.max(12, Math.round(rect.w * 0.1));
  const edgePadY = Math.max(12, Math.round(rect.h * 0.1));
  return clampRect(
    {
      x: rect.x - edgePadX,
      y: rect.y - edgePadY,
      w: rect.w + edgePadX * 2,
      h: rect.h + edgePadY * 2,
    },
    frameW,
    frameH,
  );
}

/**
 * Inference ROIs for a zone. Calibration rect is NEVER shrunk.
 * DEALER (wide): overlapping tiles covering the full existing ROI.
 * Players: single padded crop (unchanged).
 */
function zoneInferenceRois(
  zone: ZoneId,
  rect: Rect,
  frameW: number,
  frameH: number,
): Rect[] {
  if (zone !== 'DEALER') {
    return [paddedZoneRoi(rect, frameW, frameH)];
  }

  // Keep full banque height; tile along the long axis only when wide.
  const aspect = rect.w / Math.max(1, rect.h);
  if (aspect <= 1.55) {
    return [paddedZoneRoi(rect, frameW, frameH)];
  }

  // Tile width ≈ zone height * 1.45 so letterbox keeps cards large; 30% overlap.
  const tileW = Math.max(Math.round(rect.h * 1.45), Math.round(rect.w / 3));
  const step = Math.max(16, Math.round(tileW * 0.7));
  const tiles: Rect[] = [];
  for (let x = rect.x; x < rect.x + rect.w - 8; x += step) {
    const w = Math.min(tileW, rect.x + rect.w - x);
    tiles.push(
      clampRect({ x, y: rect.y, w, h: rect.h }, frameW, frameH),
    );
    if (x + w >= rect.x + rect.w - 1) break;
  }
  // Guarantee the right edge of the calibrated ROI is covered
  const last = tiles[tiles.length - 1];
  if (!last || last.x + last.w < rect.x + rect.w - 2) {
    const w = Math.min(tileW, rect.w);
    tiles.push(
      clampRect(
        { x: rect.x + rect.w - w, y: rect.y, w, h: rect.h },
        frameW,
        frameH,
      ),
    );
  }
  return tiles.length ? tiles : [paddedZoneRoi(rect, frameW, frameH)];
}

function cropImageData(frame: ImageData, roi: Rect): ImageData {
  const data = new Uint8ClampedArray(roi.w * roi.h * 4);
  for (let y = 0; y < roi.h; y++) {
    const src = ((roi.y + y) * frame.width + roi.x) * 4;
    const dst = y * roi.w * 4;
    data.set(frame.data.subarray(src, src + roi.w * 4), dst);
  }
  return new ImageData(data, roi.w, roi.h);
}

function parseLabel(label: string): { rank: Rank; suit: Suit } | null {
  if (label.length < 2) return null;
  const suitLetter = label.slice(-1);
  const rankStr = label.slice(0, -1);
  const suit = SUIT_MAP[suitLetter];
  if (!suit) return null;
  const rank = rankStr as Rank;
  const ok: Rank[] = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
  if (!ok.includes(rank)) return null;
  return { rank, suit };
}

function letterboxToTensor(
  ort: OrtModule,
  frame: ImageData,
  size: number,
): {
  tensor: import('onnxruntime-web').Tensor;
  scale: number;
  padX: number;
  padY: number;
} {
  const scale = Math.min(size / frame.width, size / frame.height);
  const nw = Math.round(frame.width * scale);
  const nh = Math.round(frame.height * scale);
  const padX = Math.floor((size - nw) / 2);
  const padY = Math.floor((size - nh) / 2);

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, size, size);

  const src = document.createElement('canvas');
  src.width = frame.width;
  src.height = frame.height;
  src.getContext('2d')!.putImageData(frame, 0, 0);
  ctx.drawImage(src, padX, padY, nw, nh);

  const img = ctx.getImageData(0, 0, size, size);
  const float = new Float32Array(3 * size * size);
  let i = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = (y * size + x) * 4;
      // RGB 0..1 — matches Ultralytics training (NOT BGR)
      float[i] = img.data[p] / 255;
      float[size * size + i] = img.data[p + 1] / 255;
      float[2 * size * size + i] = img.data[p + 2] / 255;
      i++;
    }
  }
  return {
    tensor: new ort.Tensor('float32', float, [1, 3, size, size]),
    scale,
    padX,
    padY,
  };
}

function parseYoloV8(
  data: Float32Array,
  dims: readonly number[],
  confThr: number,
  cropW: number,
  cropH: number,
  scale: number,
  padX: number,
  padY: number,
  zone: ZoneId,
  roiOrigin: Rect,
): { hits: YoloCardHit[]; maxScore: number; rawCount: number } {
  let numPred = 0;
  let channels = 0;
  let planar = true;
  if (dims.length === 3) {
    if (dims[1] < dims[2]) {
      channels = dims[1];
      numPred = dims[2];
      planar = true;
    } else {
      numPred = dims[1];
      channels = dims[2];
      planar = false;
    }
  } else {
    return { hits: [], maxScore: 0, rawCount: 0 };
  }

  const nc = channels - 4;
  const hits: YoloCardHit[] = [];
  let maxScore = 0;
  let rawCount = 0;

  for (let i = 0; i < numPred; i++) {
    let cx: number;
    let cy: number;
    let w: number;
    let h: number;
    let bestCls = 0;
    let bestScore = -1;

    if (planar) {
      cx = data[0 * numPred + i];
      cy = data[1 * numPred + i];
      w = data[2 * numPred + i];
      h = data[3 * numPred + i];
      for (let c = 0; c < nc; c++) {
        const s = data[(4 + c) * numPred + i];
        if (s > bestScore) {
          bestScore = s;
          bestCls = c;
        }
      }
    } else {
      const base = i * channels;
      cx = data[base];
      cy = data[base + 1];
      w = data[base + 2];
      h = data[base + 3];
      for (let c = 0; c < nc; c++) {
        const s = data[base + 4 + c];
        if (s > bestScore) {
          bestScore = s;
          bestCls = c;
        }
      }
    }

    maxScore = Math.max(maxScore, bestScore);
    if (bestScore < confThr) continue;
    rawCount++;
    const label = CLASS_NAMES[bestCls];
    if (!label) continue;
    const parsed = parseLabel(label);
    if (!parsed) continue;

    // Undo letterbox → crop space → frame space
    const x1 = (cx - w / 2 - padX) / scale + roiOrigin.x;
    const y1 = (cy - h / 2 - padY) / scale + roiOrigin.y;
    const x2 = (cx + w / 2 - padX) / scale + roiOrigin.x;
    const y2 = (cy + h / 2 - padY) / scale + roiOrigin.y;

    // Model detects INDEX corners — expand slightly so zone overlay is visible
    const pad = 8;
    const bbox: Rect = {
      x: x1 - pad,
      y: y1 - pad,
      w: Math.max(12, x2 - x1) + pad * 2,
      h: Math.max(12, y2 - y1) + pad * 2,
    };

    const candidate: DetectionCandidate = {
      id: `yolo_${zone}_${Math.round(bbox.x)}_${Math.round(bbox.y)}`,
      bbox,
      centroid: { x: bbox.x + bbox.w / 2, y: bbox.y + bbox.h / 2 },
      zone,
      area: bbox.w * bbox.h,
      aspectRatio: bbox.h / (bbox.w || 1),
      corners: [
        { x: bbox.x, y: bbox.y },
        { x: bbox.x + bbox.w, y: bbox.y },
        { x: bbox.x + bbox.w, y: bbox.y + bbox.h },
        { x: bbox.x, y: bbox.y + bbox.h },
      ],
    };

    hits.push({
      bbox,
      rank: parsed.rank,
      suit: parsed.suit,
      label,
      confidence: bestScore,
      zone,
      candidate,
    });
  }

  // Silence unused crop dims (kept for API clarity)
  void cropW;
  void cropH;

  return { hits, maxScore, rawCount };
}

/** Pretty print QC → Q♣ */
export function prettyCardCode(code: string): string {
  return code
    .replace(/S$/, '♠')
    .replace(/H$/, '♥')
    .replace(/D$/, '♦')
    .replace(/C$/, '♣');
}

function nmsHits(hits: YoloCardHit[], iouThr: number): YoloCardHit[] {
  const sorted = [...hits].sort((a, b) => b.confidence - a.confidence);
  const kept: YoloCardHit[] = [];
  for (const h of sorted) {
    let ok = true;
    for (const k of kept) {
      if (iou(h.bbox, k.bbox) > iouThr) {
        ok = false;
        break;
      }
    }
    if (ok) kept.push(h);
  }
  return kept;
}

function iou(a: Rect, b: Rect): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}
