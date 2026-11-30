import type { ZoneId } from '@bk/shared';
import type { Rect } from '@bk/vision';
import { YoloCardModel, prettyCardCode, type YoloCardHit } from './yoloCards';
import { submitCardIdentified, type VisionZoneKey } from './visionApi';

type ZoneKey = VisionZoneKey;

/** Identity phase — independent from presence EMPTY / CARD_PRESENT */
export type IdentityPhase =
  | 'EMPTY'
  | 'IDENTIFYING'
  | 'UNKNOWN'
  | 'CONFIRMED'
  | 'STABLE';

export interface ZoneIdentityView {
  phase: IdentityPhase;
  /** Pretty codes once confirmed, else '…' / 'IDENTITY_UNKNOWN' / 'IDENTIFYING' */
  display: string;
  codes: string[];
}

interface FrameObs {
  label: string | null; // null = miss this frame
  conf: number;
  bbox: Rect | null;
}

interface ZoneTrack {
  /** Sliding window of recent observations */
  window: FrameObs[];
  /** Confirmed physical cards still in the zone (order = enter order) */
  confirmed: string[];
  /** Already injected into blackjack this placement */
  injected: Set<string>;
  phase: IdentityPhase;
}

export interface YoloIdentityConfig {
  /** Raw YOLO floor — below this the hit is ignored entirely */
  detectConf: number;
  /** Min conf to count toward confirmation */
  voteConf: number;
  /** Min conf to allow CARD_CONFIRMED */
  confirmConf: number;
  /** Consecutive agreeing observations required */
  confirmHits: number;
  /** Window size for majority vote */
  windowSize: number;
  /** Min IoU between successive boxes of same label */
  minIoU: number;
  /** Extra hits required when conf is only medium */
  mediumExtraHits: number;
  /** Medium band upper bound */
  mediumConfMax: number;
}

const DEFAULTS: YoloIdentityConfig = {
  detectConf: 0.3,
  voteConf: 0.38,
  confirmConf: 0.42,
  confirmHits: 3,
  windowSize: 7,
  minIoU: 0.25,
  mediumExtraHits: 2,
  mediumConfMax: 0.55,
};

/**
 * Presence (EMPTY / CARD_PRESENT) stays in ZonePresenceTracker.
 * This module ONLY validates identity and emits CARD_CONFIRMED → blackjack.
 * Never invents a card from a single weak frame.
 */
export class YoloZoneIdentity {
  readonly model: YoloCardModel;
  private cfg: YoloIdentityConfig;
  private busy = false;
  private tracks = new Map<ZoneKey, ZoneTrack>();
  private lastInferMs = 0;

  constructor(cfg: Partial<YoloIdentityConfig> = {}) {
    this.cfg = { ...DEFAULTS, ...cfg };
    this.model = new YoloCardModel({
      confThr: this.cfg.detectConf,
      iouThr: 0.45,
    });
  }

  get ready(): boolean {
    return this.model.ready;
  }

  get lastInferenceMs(): number {
    return this.lastInferMs;
  }

  get ep(): string {
    return this.model.executionProvider;
  }

  async load(): Promise<void> {
    await this.model.load('/models/playing-cards.onnx');
  }

  clearZone(zone: ZoneKey): void {
    this.tracks.delete(zone);
  }

  clearAll(): void {
    this.tracks.clear();
  }

  view(zone: ZoneKey): ZoneIdentityView {
    const t = this.tracks.get(zone);
    if (!t || t.phase === 'EMPTY') {
      return { phase: 'EMPTY', display: '…', codes: [] };
    }
    if (t.confirmed.length) {
      return {
        phase: t.phase === 'CONFIRMED' ? 'CONFIRMED' : 'STABLE',
        display: t.confirmed.map(prettyCardCode).join(' '),
        codes: [...t.confirmed],
      };
    }
    if (t.phase === 'UNKNOWN') {
      return { phase: 'UNKNOWN', display: 'IDENTITY_UNKNOWN', codes: [] };
    }
    return { phase: 'IDENTIFYING', display: 'IDENTIFYING', codes: [] };
  }

  prettyOf(zone: ZoneKey): string {
    return this.view(zone).display;
  }

  cardsOf(zone: ZoneKey): string[] {
    return this.view(zone).codes;
  }

  /**
   * Async infer on PRESENT zones only. Never blocks the camera RAF.
   * onUpdate fires only on CARD_CONFIRMED (new card) or phase display change.
   */
  tryInfer(
    frame: ImageData,
    presentZones: Array<{ zone: ZoneKey; rect: Rect }>,
    sessionId: string,
    onUpdate: (
      zone: ZoneKey,
      view: ZoneIdentityView,
      confirmedNew: string | null,
    ) => void,
  ): void {
    if (this.busy || !this.model.ready || !presentZones.length) return;
    this.busy = true;
    void this.run(frame, presentZones, sessionId, onUpdate).finally(() => {
      this.busy = false;
    });
  }

  private trackOf(zone: ZoneKey): ZoneTrack {
    let t = this.tracks.get(zone);
    if (!t) {
      t = {
        window: [],
        confirmed: [],
        injected: new Set(),
        phase: 'EMPTY',
      };
      this.tracks.set(zone, t);
    }
    return t;
  }

  private async run(
    frame: ImageData,
    presentZones: Array<{ zone: ZoneKey; rect: Rect }>,
    sessionId: string,
    onUpdate: (
      zone: ZoneKey,
      view: ZoneIdentityView,
      confirmedNew: string | null,
    ) => void,
  ): Promise<void> {
    const hits = await this.model.detectZones(
      frame,
      presentZones.map((z) => ({ zone: z.zone as ZoneId, rect: z.rect })),
    );
    this.lastInferMs = this.model.getLastDebug()?.inferenceMs ?? 0;

    const byZone = new Map<ZoneKey, YoloCardHit[]>();
    for (const h of hits) {
      if (!h.zone) continue;
      if (h.confidence < this.cfg.voteConf) continue; // low conf = ignore, never invent
      const z = h.zone as ZoneKey;
      const list = byZone.get(z) ?? [];
      list.push(h);
      byZone.set(z, list);
    }

    for (const { zone, rect: zoneRect } of presentZones) {
      const t = this.trackOf(zone);
      const zh = byZone.get(zone) ?? [];

      // Best single observation this frame (highest conf), must sit inside zone
      let best: YoloCardHit | null = null;
      for (const h of zh) {
        if (!bboxMostlyInZone(h.bbox, zoneRect)) continue;
        if (!best || h.confidence > best.confidence) best = h;
      }

      const obs: FrameObs = best
        ? { label: best.label, conf: best.confidence, bbox: { ...best.bbox } }
        : { label: null, conf: 0, bbox: null };

      t.window.push(obs);
      if (t.window.length > this.cfg.windowSize) t.window.shift();

      // Already confirmed cards stay until presence clearZone — misses don't invent/remove
      if (t.confirmed.length) {
        t.phase = 'STABLE';
        // Additional physical card in same hand (exclude already confirmed labels)
        const neu = this.tryConfirmNew(t, zone, sessionId);
        if (neu) {
          t.window = []; // fresh window for any further card
          onUpdate(zone, this.view(zone), neu);
        }
        continue;
      }

      // No confirmed card yet — evaluate window
      const decision = this.decideFromWindow(t, new Set());
      if (decision.kind === 'confirm') {
        t.confirmed.push(decision.label);
        t.phase = 'CONFIRMED';
        t.window = []; // prevent immediate re-use / duplication noise
        this.inject(sessionId, zone, decision.label, decision.conf, t);
        onUpdate(zone, this.view(zone), decision.label);
      } else if (decision.kind === 'identifying') {
        if (t.phase !== 'IDENTIFYING') {
          t.phase = 'IDENTIFYING';
          onUpdate(zone, this.view(zone), null);
        } else {
          t.phase = 'IDENTIFYING';
        }
      } else if (decision.kind === 'unknown') {
        if (t.phase !== 'UNKNOWN') {
          t.phase = 'UNKNOWN';
          onUpdate(zone, this.view(zone), null);
        }
      } else {
        // empty window / only misses while presence says present
        t.phase = 'IDENTIFYING';
      }
    }
  }

  private tryConfirmNew(
    t: ZoneTrack,
    zone: ZoneKey,
    sessionId: string,
  ): string | null {
    const exclude = new Set(t.confirmed);
    const decision = this.decideFromWindow(t, exclude);
    if (decision.kind !== 'confirm') return null;
    if (t.confirmed.includes(decision.label)) return null;
    t.confirmed.push(decision.label);
    this.inject(sessionId, zone, decision.label, decision.conf, t);
    return decision.label;
  }

  private decideFromWindow(
    t: ZoneTrack,
    exclude: Set<string>,
  ):
    | { kind: 'confirm'; label: string; conf: number }
    | { kind: 'identifying' }
    | { kind: 'unknown' }
    | { kind: 'empty' } {
    const hits = t.window.filter(
      (o) =>
        o.label &&
        o.conf >= this.cfg.voteConf &&
        !exclude.has(o.label),
    );
    if (!hits.length) {
      return t.window.length ? { kind: 'identifying' } : { kind: 'empty' };
    }

    // Tally by label
    const scores = new Map<
      string,
      { n: number; confSum: number; confMax: number; bboxes: Rect[] }
    >();
    for (const o of hits) {
      const label = o.label!;
      const cur = scores.get(label) ?? {
        n: 0,
        confSum: 0,
        confMax: 0,
        bboxes: [],
      };
      cur.n += 1;
      cur.confSum += o.conf;
      cur.confMax = Math.max(cur.confMax, o.conf);
      if (o.bbox) cur.bboxes.push(o.bbox);
      scores.set(label, cur);
    }

    const ranked = [...scores.entries()].sort((a, b) => b[1].n - a[1].n);
    const [bestLabel, best] = ranked[0];
    const second = ranked[1]?.[1];

    const avgConf = best.confSum / best.n;
    const need =
      avgConf < this.cfg.mediumConfMax
        ? this.cfg.confirmHits + this.cfg.mediumExtraHits
        : this.cfg.confirmHits;

    // Ambiguous: two labels competing → UNKNOWN / keep identifying, never pick
    if (second && second.n >= best.n - 1 && second.n >= 2) {
      return { kind: 'unknown' };
    }
    if (second && second.n >= Math.ceil(need * 0.66) && best.n < need) {
      return { kind: 'identifying' };
    }

    // Spatial stability: successive boxes for best label must overlap
    if (best.bboxes.length >= 2) {
      let stable = true;
      for (let i = 1; i < best.bboxes.length; i++) {
        if (iou(best.bboxes[i - 1], best.bboxes[i]) < this.cfg.minIoU) {
          stable = false;
          break;
        }
      }
      if (!stable) return { kind: 'identifying' };
    }

    // Not enough agreeing hits yet
    if (best.n < need) {
      return avgConf >= this.cfg.voteConf
        ? { kind: 'identifying' }
        : { kind: 'unknown' };
    }

    // Confidence too low → UNKNOWN (never invent a bad card)
    if (avgConf < this.cfg.confirmConf && best.confMax < this.cfg.confirmConf) {
      return { kind: 'unknown' };
    }

    // Last `need` observations of this label must be coherent (no flip-flop tail)
    const recentSame = [...hits].reverse().filter((o) => o.label === bestLabel);
    if (recentSame.length < need) return { kind: 'identifying' };
    const lastNeed = recentSame.slice(0, need);
    if (lastNeed.some((o) => o.conf < this.cfg.voteConf)) {
      return { kind: 'identifying' };
    }

    return {
      kind: 'confirm',
      label: bestLabel,
      conf: Math.max(avgConf, best.confMax * 0.9),
    };
  }

  private inject(
    sessionId: string,
    zone: ZoneKey,
    label: string,
    conf: number,
    t: ZoneTrack,
  ): void {
    if (t.injected.has(label)) return; // no duplication
    t.injected.add(label);
    const m = label.match(/^(10|[A2-9JQK])([SHDC])$/);
    if (!m) return;
    const suitMap = {
      S: 'SPADES',
      H: 'HEARTS',
      D: 'DIAMONDS',
      C: 'CLUBS',
    } as const;
    void submitCardIdentified(
      sessionId.toUpperCase(),
      zone,
      { rank: m[1], suit: suitMap[m[2] as keyof typeof suitMap] },
      conf,
      'VISION',
    );
  }
}

function bboxMostlyInZone(box: Rect, zone: Rect): boolean {
  const x1 = Math.max(box.x, zone.x);
  const y1 = Math.max(box.y, zone.y);
  const x2 = Math.min(box.x + box.w, zone.x + zone.w);
  const y2 = Math.min(box.y + box.h, zone.y + zone.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const area = Math.max(1, box.w * box.h);
  return inter / area >= 0.5;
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
