import { createVisionProvider } from './providers/index.js';
import { CardTrackerRegistry } from './cardTracker.js';
import { probeGeminiModel, resolveGeminiModel } from './geminiModel.js';
import type { GeminiVisionProvider } from './providers/gemini.js';
import type {
  CardTrackEvent,
  SessionVisionState,
  VisionAnalyzeRequest,
  VisionZoneKey,
  VisionZoneResult,
} from './types.js';

export class VisionService {
  private trackers = new CardTrackerRegistry();
  private primary;
  private fallback;
  private providerName: string;
  private gemini: GeminiVisionProvider | null;
  private cooldowns = new Map<string, number>();
  /** Per-zone cooldown after a successful/attempted call */
  private cooldownMs = Number(
    process.env.GEMINI_COOLDOWN_MS || process.env.VISION_COOLDOWN_MS || 3000,
  );
  /** How long the 429 circuit stays open (no retries) */
  private quotaCooldownMs = Number(process.env.GEMINI_QUOTA_COOLDOWN_MS || 300_000);
  private circuitOpenUntil = 0;
  private modelStatus: 'AVAILABLE' | 'ERROR' | 'QUOTA' | 'UNKNOWN' = 'UNKNOWN';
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
    console.log(`COOLDOWN_MS: ${this.cooldownMs}`);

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

  private refreshCircuit(): void {
    if (this.circuitOpenUntil > 0 && Date.now() >= this.circuitOpenUntil) {
      this.circuitOpenUntil = 0;
      if (this.modelStatus === 'QUOTA') {
        this.modelStatus = 'AVAILABLE';
        this.modelDetail = 'quota circuit reset — try carefully';
        this.gemini?.setQuotaExceeded(false);
        this.gemini?.setOnline(true, '');
        console.log('[vision] GEMINI circuit CLOSED — quota cooldown elapsed');
      }
    }
  }

  private openQuotaCircuit(detail: string): void {
    this.modelStatus = 'QUOTA';
    this.modelDetail = detail.slice(0, 280);
    this.circuitOpenUntil = Date.now() + this.quotaCooldownMs;
    this.gemini?.setQuotaExceeded(true, this.modelDetail);
    console.warn(
      `[vision] GEMINI_QUOTA_EXCEEDED — circuit OPEN for ${this.quotaCooldownMs}ms. No further API calls.`,
    );
  }

  status() {
    this.refreshCircuit();
    const model = this.primary.model || resolveGeminiModel();
    const quotaBlocked =
      this.modelStatus === 'QUOTA' || Boolean(this.gemini?.isQuotaExceeded());
    const online =
      !quotaBlocked &&
      (this.primary.name === 'gemini'
        ? this.modelStatus === 'AVAILABLE' && this.primary.isReady()
        : this.primary.isReady());

    return {
      ready: online,
      online,
      vision: quotaBlocked ? 'QUOTA' : online ? 'ONLINE' : 'OFFLINE',
      quotaExceeded: quotaBlocked,
      circuitOpenUntil: this.circuitOpenUntil || null,
      circuitRemainingMs: this.circuitOpenUntil
        ? Math.max(0, this.circuitOpenUntil - Date.now())
        : 0,
      provider: this.primary.name,
      model,
      modelStatus: this.modelStatus,
      modelDetail: this.modelDetail,
      probed: this.probed,
      cooldownMs: this.cooldownMs,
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

  /** Local card removal — zero Gemini calls. */
  clearZone(
    sessionId: string,
    zone: VisionZoneKey,
  ): { events: CardTrackEvent[]; state: SessionVisionState } {
    const tracker = this.trackers.get(sessionId);
    const events = tracker.clearZone(zone);
    return { events, state: tracker.getState() };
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
    this.refreshCircuit();

    if (this.modelStatus === 'QUOTA' || this.gemini?.isQuotaExceeded()) {
      throw new Error(
        `GEMINI_QUOTA_EXCEEDED — circuit open ${Math.ceil((this.circuitOpenUntil - Date.now()) / 1000)}s remaining. ${this.modelDetail}`,
      );
    }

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

    // Reserve cooldown slot BEFORE the call so parallel clients cannot stampede
    this.cooldowns.set(key, Date.now());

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
      if (/HTTP 429|QUOTA_EXCEEDED|quota/i.test(msg)) {
        this.openQuotaCircuit(msg);
      }
      if (this.fallback?.isReady() && !/429|QUOTA/i.test(msg)) {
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
