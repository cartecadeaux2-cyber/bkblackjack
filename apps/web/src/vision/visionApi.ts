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
  injectResults?: Array<{
    ok: boolean;
    reason?: string;
    pipeline?: string[];
  }>;
}

export interface CropPacket {
  /** Exact data URL that will be sent (same JPEG bytes as API) */
  dataUrl: string;
  /** base64 without prefix */
  base64: string;
  width: number;
  height: number;
  bytes: number;
  cropMs: number;
}

export async function fetchVisionStatus() {
  const res = await fetch(`${CONFIG.apiUrl}/api/vision/status`);
  return res.json() as Promise<{
    ready: boolean;
    online?: boolean;
    vision?: 'ONLINE' | 'OFFLINE' | 'QUOTA';
    quotaExceeded?: boolean;
    circuitRemainingMs?: number;
    provider: string;
    model: string;
    modelStatus?: 'AVAILABLE' | 'ERROR' | 'QUOTA' | 'UNKNOWN';
    modelDetail?: string;
    cooldownMs?: number;
    hasGeminiKey: boolean;
    hasOpenAIKey: boolean;
  }>;
}

/** TEST 1 — no camera, no Gemini. Same path as real detection. */
export async function injectDebugCard(
  sessionId: string,
  zone: VisionZoneKey = 'PLAYER_1',
  card: string | { rank: string; suit: string } = 'AH',
) {
  const res = await fetch(`${CONFIG.apiUrl}/api/debug/add-card`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessionId, zone, card, source: 'TEST' }),
  });
  const json = await res.json();
  return { httpStatus: res.status, ...json } as {
    httpStatus: number;
    ok: boolean;
    reason?: string;
    autoStartedRound?: boolean;
    expected?: unknown;
    pipeline?: string[];
    state?: unknown;
    error?: string;
  };
}

/** Local presence cleared — no Gemini. */
export async function clearVisionZone(sessionId: string, zone: VisionZoneKey) {
  const res = await fetch(`${CONFIG.apiUrl}/api/vision/clear-zone`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessionId, zone }),
  });
  return res.json() as Promise<{
    events: Array<{ type: string; zone: string }>;
    state: VisionAnalyzeResponse['state'];
  }>;
}

export async function analyzeZoneCrop(
  sessionId: string,
  zone: VisionZoneKey,
  imageBase64: string,
  mimeType = 'image/jpeg',
  signal?: AbortSignal,
): Promise<VisionAnalyzeResponse> {
  const res = await fetch(`${CONFIG.apiUrl}/api/vision/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sessionId, zone, imageBase64, mimeType }),
    signal,
  });
  const json = (await res.json()) as VisionAnalyzeResponse & {
    error?: string;
    quotaExceeded?: boolean;
  };
  if (!res.ok) {
    const err = new Error(json.error || `HTTP ${res.status}`) as Error & {
      httpStatus?: number;
      body?: unknown;
      quotaExceeded?: boolean;
    };
    err.httpStatus = res.status;
    err.body = json;
    err.quotaExceeded = Boolean(json.quotaExceeded || res.status === 429);
    throw err;
  }
  return json;
}

/**
 * Build the EXACT JPEG that will be posted to Gemini.
 * Light upscale if crop is tiny; high JPEG quality; no destructive filters.
 */
export function buildCropPacket(
  source: HTMLCanvasElement,
  rect: { x: number; y: number; w: number; h: number },
  quality = 0.92,
): CropPacket {
  const t0 = performance.now();
  const rw = Math.max(8, Math.round(rect.w));
  const rh = Math.max(8, Math.round(rect.h));
  // Target ~480 on long side for Flash readability without huge payloads
  const long = Math.max(rw, rh);
  const scale = long < 280 ? 480 / long : long > 640 ? 640 / long : 1;

  const c = document.createElement('canvas');
  c.width = Math.max(32, Math.round(rw * scale));
  c.height = Math.max(32, Math.round(rh * scale));
  const ctx = c.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, rect.x, rect.y, rect.w, rect.h, 0, 0, c.width, c.height);

  const dataUrl = c.toDataURL('image/jpeg', quality);
  const base64 = dataUrl.replace(/^data:image\/jpeg;base64,/, '');
  const bytes = Math.round((base64.length * 3) / 4);

  return {
    dataUrl,
    base64,
    width: c.width,
    height: c.height,
    bytes,
    cropMs: Math.round((performance.now() - t0) * 10) / 10,
  };
}

/** Mean absolute luma diff 0..255 between two 16x16 downsamples — local change score */
export function cropDiffScore(
  source: HTMLCanvasElement,
  rect: { x: number; y: number; w: number; h: number },
  prevLuma: Float32Array | null,
): { score: number; luma: Float32Array } {
  const size = 16;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(source, rect.x, rect.y, rect.w, rect.h, 0, 0, size, size);
  const data = ctx.getImageData(0, 0, size, size).data;
  const luma = new Float32Array(size * size);
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    luma[p] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  if (!prevLuma || prevLuma.length !== luma.length) {
    return { score: 999, luma };
  }
  let sum = 0;
  for (let i = 0; i < luma.length; i++) sum += Math.abs(luma[i] - prevLuma[i]);
  return { score: sum / luma.length, luma };
}
