import { createVisionProvider } from './providers/index.js';
import { CardTrackerRegistry } from './cardTracker.js';
import { probeGeminiModel, resolveGeminiModel } from './geminiModel.js';
import type { GeminiVisionProvider } from './providers/gemini.js';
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
  private gemini: GeminiVisionProvider | null;
  private cooldowns = new Map<string, number>();
  private cooldownMs = Number(process.env.VISION_COOLDOWN_MS || 800);
  private modelStatus: 'AVAILABLE' | 'ERROR' | 'UNKNOWN' = 'UNKNOWN';
  private modelDetail = '';
  private probed = false;

  constructor() {
    const created = createVisionProvider();
    this.primary = created.primary;
    this.fallback = created.fallback;
    this.providerName = created.providerName;
    this.gemini = created.gemini;
  }

  /** Call once at boot — verifies GEMINI_MODEL exists for the API key. */
  async init(): Promise<void> {
    const key = process.env.GEMINI_API_KEY || '';
    const model = resolveGeminiModel();

    console.log('========== GEMINI PROVIDER ==========');
    console.log(`MODEL: ${model}`);

    if ((process.env.VISION_PROVIDER || 'gemini').toLowerCase() !== 'gemini' && !key) {
      this.modelStatus = 'UNKNOWN';
      this.modelDetail = 'provider is not gemini';
      console.log(`STATUS: SKIPPED (${this.modelDetail})`);
      console.log('====================================');
      this.probed = true;
      return;
    }

    if (!key) {
      this.modelStatus = 'ERROR';
      this.modelDetail = 'GEMINI_API_KEY missing';
      this.gemini?.setOnline(false, this.modelDetail);
      console.log('STATUS: ERROR');
      console.log(`DETAIL: ${this.modelDetail}`);
      console.log('====================================');
      this.probed = true;
      return;
    }

    const probe = await probeGeminiModel(key, model);
    this.modelStatus = probe.status;
    this.modelDetail = probe.detail;
    this.gemini?.setOnline(probe.available, probe.detail);
    this.probed = true;

    console.log(`STATUS: ${probe.status}`);
    if (!probe.available) console.log(`DETAIL: ${probe.detail}`);
    console.log('====================================');
  }

  status() {
    const model = this.primary.model || resolveGeminiModel();
    const online =
      this.primary.name === 'gemini'
        ? this.modelStatus === 'AVAILABLE' && this.primary.isReady()
        : this.primary.isReady();

    return {
      ready: online,
      online,
      vision: online ? 'ONLINE' : 'OFFLINE',
      provider: this.primary.name,
      model,
      modelStatus: this.modelStatus,
      modelDetail: this.modelDetail,
      probed: this.probed,
      fallback: this.fallback?.name ?? null,
      fallbackReady: this.fallback?.isReady() ?? false,
      envProvider: process.env.VISION_PROVIDER || 'gemini',
      geminiModelEnv: process.env.GEMINI_MODEL || null,
      visionModelEnv: process.env.VISION_MODEL || null,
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
    if (
      this.primary.name === 'gemini' &&
      this.modelStatus === 'ERROR' &&
      !this.primary.isReady()
    ) {
      throw new Error(
        `VISION OFFLINE — Gemini model ${this.primary.model} unavailable. ${this.modelDetail}`,
      );
    }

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
      const msg = err instanceof Error ? err.message : String(err);
      if (/HTTP 404/.test(msg)) {
        this.modelStatus = 'ERROR';
        this.modelDetail = msg.slice(0, 280);
        this.gemini?.setOnline(false, this.modelDetail);
      }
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
