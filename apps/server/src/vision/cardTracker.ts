import type {
  CardTrackEvent,
  SessionVisionState,
  VisionCard,
  VisionZoneKey,
  VisionZoneResult,
  VisionZoneStatus,
  ZoneHandState,
} from './types.js';

const ZONES: VisionZoneKey[] = ['DEALER', 'PLAYER_1', 'PLAYER_2', 'PLAYER_3'];

interface PendingObs {
  signature: string;
  cards: VisionCard[];
  status: VisionZoneStatus;
  confidence: number;
  hits: number;
}

export interface CardTrackerOptions {
  /** Consecutive matching AI readings required to commit */
  confirmHits: number;
  minConfidence: number;
}

const DEFAULTS: CardTrackerOptions = {
  confirmHits: 1, // Flash + local change already gated; 1 hit for speed
  minConfidence: 0.45,
};

/**
 * Temporal card tracker per session.
 * Does not invent cards — only commits after repeated consistent Vision results.
 */
export class CardTracker {
  private committed = new Map<VisionZoneKey, ZoneHandState>();
  private pending = new Map<VisionZoneKey, PendingObs>();
  private opts: CardTrackerOptions;
  private apiCalls = 0;
  private lastAnalysis = '';
  private provider = '';
  private model = '';
  private ready = false;

  constructor(
    private sessionId: string,
    opts: Partial<CardTrackerOptions> = {},
  ) {
    this.opts = { ...DEFAULTS, ...opts };
    for (const z of ZONES) {
      this.committed.set(z, emptyZone(z));
    }
  }

  setProviderMeta(provider: string, model: string, ready: boolean): void {
    this.provider = provider;
    this.model = model;
    this.ready = ready;
  }

  getState(): SessionVisionState {
    const zones = {} as SessionVisionState['zones'];
    for (const z of ZONES) {
      zones[z] = this.committed.get(z) ?? emptyZone(z);
    }
    return {
      sessionId: this.sessionId,
      zones,
      apiCalls: this.apiCalls,
      lastAnalysis: this.lastAnalysis,
      provider: this.provider,
      model: this.model,
      ready: this.ready,
    };
  }

  /**
   * Local presence cleared (card removed) — no Gemini call.
   * Emits CARD_REMOVED for any committed cards in the zone.
   */
  clearZone(zone: VisionZoneKey): CardTrackEvent[] {
    this.pending.delete(zone);
    const before = this.committed.get(zone) ?? emptyZone(zone);
    if (before.cards.length === 0 && before.status === 'empty') {
      return [];
    }
    const after = emptyZone(zone);
    const events = diffHands(before, after);
    this.committed.set(zone, after);
    this.lastAnalysis = `${zone} → empty [local clear]`;
    return events;
  }

  /**
   * Ingest one Vision AI reading. Returns committed diff events only when stable.
   */
  ingest(result: VisionZoneResult): CardTrackEvent[] {
    this.apiCalls += 1;
    this.provider = result.provider;
    this.model = result.model;
    this.lastAnalysis = `${result.zone} → ${result.status} [${result.cards.map((c) => c.code).join(',')}]`;

    if (result.status === 'unclear' || result.confidence < this.opts.minConfidence * 0.5) {
      // Do not change committed state on unclear
      this.pending.delete(result.zone);
      return [];
    }

    // Gemini/identity must NEVER clear a zone — only local clearZone (physical removal)
    if (result.status === 'empty' || result.cards.length === 0) {
      this.pending.delete(result.zone);
      return [];
    }

    const signature = zoneSignature(result.status, result.cards);
    const prevPend = this.pending.get(result.zone);
    if (prevPend && prevPend.signature === signature) {
      prevPend.hits += 1;
      prevPend.cards = result.cards;
      prevPend.status = result.status;
      prevPend.confidence = result.confidence;
    } else {
      this.pending.set(result.zone, {
        signature,
        cards: result.cards,
        status: result.status,
        confidence: result.confidence,
        hits: 1,
      });
    }

    const pend = this.pending.get(result.zone)!;
    if (pend.hits < this.opts.confirmHits) return [];
    if (pend.confidence < this.opts.minConfidence && pend.status === 'cards') {
      return [];
    }

    const before = this.committed.get(result.zone) ?? emptyZone(result.zone);
    const after: ZoneHandState = {
      zone: result.zone,
      status: pend.status,
      cards: pend.cards.map((c) => ({ ...c })),
      confidence: pend.confidence,
      updatedAt: Date.now(),
      lastProvider: result.provider,
    };

    const events = diffHands(before, after);
    this.committed.set(result.zone, after);
    this.pending.delete(result.zone);
    return events;
  }
}

export function zoneSignature(status: VisionZoneStatus, cards: VisionCard[]): string {
  if (status === 'empty' || cards.length === 0) return 'empty';
  return cards.map((c) => c.code).join('|');
}

export function diffHands(before: ZoneHandState, after: ZoneHandState): CardTrackEvent[] {
  const events: CardTrackEvent[] = [];
  const beforeCodes = before.cards.map((c) => c.code);
  const afterCodes = after.cards.map((c) => c.code);

  // Multiset diff (order-aware preferred: treat as lists)
  const beforeCount = countMap(beforeCodes);
  const afterCount = countMap(afterCodes);

  for (const [code, n] of afterCount) {
    const prev = beforeCount.get(code) ?? 0;
    for (let i = 0; i < n - prev; i++) {
      const card = after.cards.find((c) => c.code === code)!;
      events.push({ type: 'CARD_ADDED', zone: after.zone, card: { ...card } });
    }
  }
  for (const [code, n] of beforeCount) {
    const next = afterCount.get(code) ?? 0;
    for (let i = 0; i < n - next; i++) {
      const card = before.cards.find((c) => c.code === code)!;
      events.push({ type: 'CARD_REMOVED', zone: before.zone, card: { ...card } });
    }
  }
  return events;
}

function countMap(codes: string[]): Map<string, number> {
  const m = new Map<string, number>();
  for (const c of codes) m.set(c, (m.get(c) ?? 0) + 1);
  return m;
}

function emptyZone(zone: VisionZoneKey): ZoneHandState {
  return {
    zone,
    status: 'empty',
    cards: [],
    confidence: 1,
    updatedAt: Date.now(),
  };
}

/** In-memory trackers per session */
export class CardTrackerRegistry {
  private map = new Map<string, CardTracker>();

  get(sessionId: string): CardTracker {
    const id = sessionId.toUpperCase();
    let t = this.map.get(id);
    if (!t) {
      t = new CardTracker(id);
      this.map.set(id, t);
    }
    return t;
  }

  reset(sessionId: string): void {
    this.map.delete(sessionId.toUpperCase());
  }
}
