import type { Rank, Suit } from '@bk/shared';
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
  candidate: DetectionCandidate;
}

type OrtModule = typeof import('onnxruntime-web');

/**
 * YOLOv8n playing-cards detector (onnxruntime-web, 320²).
 * Runtime WASM loaded from CDN; model from /models/playing-cards.onnx.
 */
export class YoloCardModel {
  private ort: OrtModule | null = null;
  private session: import('onnxruntime-web').InferenceSession | null = null;
  private loading: Promise<void> | null = null;
  private readonly inputSize = 320;
  private readonly confThr: number;
  private readonly iouThr: number;

  constructor(opts?: { confThr?: number; iouThr?: number }) {
    this.confThr = opts?.confThr ?? 0.25;
    this.iouThr = opts?.iouThr ?? 0.45;
  }

  get ready(): boolean {
    return !!this.session;
  }

  async load(modelUrl = '/models/playing-cards.onnx'): Promise<void> {
    if (this.session) return;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      const ort = await import('onnxruntime-web');
      this.ort = ort;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.wasmPaths = ORT_CDN;
      this.session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
    })();
    try {
      await this.loading;
    } finally {
      this.loading = null;
    }
  }

  async detect(frame: ImageData): Promise<YoloCardHit[]> {
    if (!this.session || !this.ort) return [];

    const { tensor, scale, padX, padY } = letterboxToTensor(
      this.ort,
      frame,
      this.inputSize,
    );
    const inputName = this.session.inputNames[0];
    const feeds: Record<string, import('onnxruntime-web').Tensor> = {
      [inputName]: tensor,
    };
    const out = await this.session.run(feeds);
    const outName = this.session.outputNames[0];
    const data = out[outName].data as Float32Array;
    const dims = out[outName].dims;

    const hits = parseYoloV8(
      data,
      dims,
      this.confThr,
      frame.width,
      frame.height,
      scale,
      padX,
      padY,
    );
    return nmsHits(hits, this.iouThr);
  }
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
  ctx.fillStyle = '#114';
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
  origW: number,
  origH: number,
  scale: number,
  padX: number,
  padY: number,
): YoloCardHit[] {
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
    return [];
  }

  const nc = channels - 4;
  const hits: YoloCardHit[] = [];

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

    if (bestScore < confThr) continue;
    const label = CLASS_NAMES[bestCls];
    if (!label) continue;
    const parsed = parseLabel(label);
    if (!parsed) continue;

    const x1 = (cx - w / 2 - padX) / scale;
    const y1 = (cy - h / 2 - padY) / scale;
    const x2 = (cx + w / 2 - padX) / scale;
    const y2 = (cy + h / 2 - padY) / scale;

    const bbox: Rect = {
      x: Math.max(0, Math.min(origW - 1, x1)),
      y: Math.max(0, Math.min(origH - 1, y1)),
      w: Math.max(4, Math.min(origW, x2) - Math.max(0, x1)),
      h: Math.max(4, Math.min(origH, y2) - Math.max(0, y1)),
    };

    const candidate: DetectionCandidate = {
      id: `yolo_${Math.round(bbox.x)}_${Math.round(bbox.y)}`,
      bbox,
      centroid: { x: bbox.x + bbox.w / 2, y: bbox.y + bbox.h / 2 },
      zone: null,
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
      candidate,
    });
  }

  return hits;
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
