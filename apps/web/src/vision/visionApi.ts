import { CONFIG } from '../config';

export type VisionZoneKey = 'DEALER' | 'PLAYER_1' | 'PLAYER_2' | 'PLAYER_3';

export interface VisionCardDto {
  rank: string;
  suit: string;
  code: string;
  confidence: number;
}

export interface VisionAnalyzeResponse {
  result: {
    zone: VisionZoneKey;
    status: 'empty' | 'cards' | 'unclear';
    cards: VisionCardDto[];
    confidence: number;
    provider: string;
    model: string;
    latencyMs: number;
    raw?: unknown;
  };
  events: Array<{ type: string; zone: string; card: VisionCardDto }>;
  state: {
    zones: Record<
      VisionZoneKey,
      {
        zone: VisionZoneKey;
        status: string;
        cards: VisionCardDto[];
        confidence: number;
      }
    >;
    apiCalls: number;
    lastAnalysis: string;
    provider: string;
    model: string;
    ready: boolean;
  };
  skipped?: boolean;
  reason?: string;
  error?: string;
}

export async function fetchVisionStatus() {
  const res = await fetch(`${CONFIG.apiUrl}/api/vision/status`);
  return res.json() as Promise<{
    ready: boolean;
    provider: string;
    model: string;
    hasGeminiKey: boolean;
    hasOpenAIKey: boolean;
  }>;
}

export async function analyzeZoneCrop(
  sessionId: string,
  zone: VisionZoneKey,
  imageBase64: string,
  mimeType = 'image/jpeg',
): Promise<VisionAnalyzeResponse> {
  const res = await fetch(`${CONFIG.apiUrl}/api/vision/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessionId, zone, imageBase64, mimeType }),
  });
  const json = (await res.json()) as VisionAnalyzeResponse & { error?: string };
  if (!res.ok) throw new Error(json.error || `HTTP ${res.status}`);
  return json;
}

/** Export a canvas ROI as JPEG base64 (no data: prefix). */
export function cropToJpegBase64(
  source: HTMLCanvasElement,
  rect: { x: number; y: number; w: number; h: number },
  quality = 0.85,
): string {
  const w = Math.max(8, Math.round(rect.w));
  const h = Math.max(8, Math.round(rect.h));
  const c = document.createElement('canvas');
  // Upscale tiny crops so the VLM sees readable indexes
  const scale = Math.max(1, Math.min(2.5, 320 / Math.min(w, h)));
  c.width = Math.round(w * scale);
  c.height = Math.round(h * scale);
  const ctx = c.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(
    source,
    rect.x,
    rect.y,
    rect.w,
    rect.h,
    0,
    0,
    c.width,
    c.height,
  );
  const dataUrl = c.toDataURL('image/jpeg', quality);
  return dataUrl.replace(/^data:image\/jpeg;base64,/, '');
}

/** Cheap average-hash for crop cache (skip identical AI calls). */
export function averageHash(
  source: HTMLCanvasElement,
  rect: { x: number; y: number; w: number; h: number },
): string {
  const size = 8;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(source, rect.x, rect.y, rect.w, rect.h, 0, 0, size, size);
  const data = ctx.getImageData(0, 0, size, size).data;
  const lumas: number[] = [];
  for (let i = 0; i < data.length; i += 4) {
    lumas.push(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
  }
  const mean = lumas.reduce((a, b) => a + b, 0) / lumas.length;
  return lumas.map((v) => (v >= mean ? '1' : '0')).join('');
}

export function hamming(a: string, b: string): number {
  const n = Math.min(a.length, b.length);
  let d = 0;
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) d++;
  return d + Math.abs(a.length - b.length);
}
