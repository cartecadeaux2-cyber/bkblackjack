import { createVisionProvider } from './providers/index.js';
import { CardTrackerRegistry } from './cardTracker.js';
import type {
  CardTrackEvent,
  SessionVisionState,
  VisionAnalyzeRequest,
  VisionZoneResult,
} from './types.js';

export class VisionService {
  private trackers = new CardTrackerRegistry();
  private primary;
  private fallback;
  private providerName: string;
  private cooldowns = new Map<string, number>();
  private cooldownMs = Number(process.env.VISION_COOLDOWN_MS || 1200);

  constructor() {
    const created = createVisionProvider();
    this.primary = created.primary;
    this.fallback = created.fallback;
    this.providerName = created.providerName;
  }

  status() {
    return {
      ready: this.primary.isReady(),
      provider: this.primary.name,
      model: this.primary.model,
      fallback: this.fallback?.name ?? null,
      fallbackReady: this.fallback?.isReady() ?? false,
      envProvider: process.env.VISION_PROVIDER || 'gemini',
      hasGeminiKey: Boolean(process.env.GEMINI_API_KEY),
      hasOpenAIKey: Boolean(process.env.OPENAI_API_KEY),
    };
  }

  getSessionState(sessionId: string): SessionVisionState {
    const t = this.trackers.get(sessionId);
    t.setProviderMeta(this.primary.name, this.primary.model, this.primary.isReady());
    return t.getState();
  }

  resetSession(sessionId: string): void {
    this.trackers.reset(sessionId);
  }

  async analyze(
    req: VisionAnalyzeRequest,
  ): Promise<{
    result: VisionZoneResult;
    events: CardTrackEvent[];
    state: SessionVisionState;
    skipped?: boolean;
    reason?: string;
  }> {
    const key = `${req.sessionId}:${req.zone}`;
    const now = Date.now();
    const last = this.cooldowns.get(key) ?? 0;
    if (now - last < this.cooldownMs) {
      return {
        result: {
          zone: req.zone,
          status: 'unclear',
          cards: [],
          confidence: 0,
          provider: this.primary.name,
          model: this.primary.model,
          latencyMs: 0,
        },
        events: [],
        state: this.getSessionState(req.sessionId),
        skipped: true,
        reason: 'cooldown',
      };
    }

    const mime = req.mimeType || 'image/jpeg';
    const t0 = Date.now();
    let partial: Omit<VisionZoneResult, 'zone' | 'latencyMs'>;

    try {
      partial = await this.primary.analyzeZoneCrop(req.imageBase64, mime, req.zone);
    } catch (err) {
      if (this.fallback?.isReady()) {
        console.warn('[vision] primary failed, fallback', err);
        partial = await this.fallback.analyzeZoneCrop(
          req.imageBase64,
          mime,
          req.zone,
        );
      } else {
        throw err;
      }
    }

    const result: VisionZoneResult = {
      ...partial,
      zone: req.zone,
      latencyMs: Date.now() - t0,
    };

    this.cooldowns.set(key, Date.now());
    const tracker = this.trackers.get(req.sessionId);
    tracker.setProviderMeta(result.provider, result.model, true);
    const events = tracker.ingest(result);

    return {
      result,
      events,
      state: tracker.getState(),
    };
  }
}

export const visionService = new VisionService();
