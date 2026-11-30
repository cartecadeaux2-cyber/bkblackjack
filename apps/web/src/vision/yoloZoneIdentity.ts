import type { ZoneId } from '@bk/shared';
import type { Rect } from '@bk/vision';
import { YoloCardModel, prettyCardCode, type YoloCardHit } from './yoloCards';
import {
  removeDetectedCard,
  submitCardIdentified,
  type VisionZoneKey,
} from './visionApi';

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
  display: string;
  codes: string[];
}

interface FrameObs {
  label: string | null;
  conf: number;
  bbox: Rect | null;
}

/** One physical card tracked by bbox inside a zone */
interface CardInstance {
  id: string;
  bbox: Rect;
  window: FrameObs[];
  confirmedLabel: string | null;
  injected: boolean;
  missStreak: number;
}

interface ZoneTrack {
  instances: CardInstance[];
  nextSeq: number;
  phase: IdentityPhase;
}

export interface YoloIdentityConfig {
  detectConf: number;
  voteConf: number;
  confirmConf: number;
  confirmHits: number;
  windowSize: number;
  minIoU: number;
  /** IoU to match a detection to an existing card instance */
  matchIoU: number;
  mediumExtraHits: number;
  mediumConfMax: number;
  /** Frames without a matching bbox before vision drops the instance */
  removeAfterMisses: number;
}

const DEFAULTS: YoloIdentityConfig = {
  detectConf: 0.25,
  voteConf: 0.34,
  confirmConf: 0.4,
  confirmHits: 3,
  windowSize: 7,
  minIoU: 0.25,
  matchIoU: 0.28,
  mediumExtraHits: 2,
  mediumConfMax: 0.55,
  removeAfterMisses: 5,
};

/**
 * Presence stays in ZonePresenceTracker.
 * Here: multi-card bbox instances → confirm → CARD_CONFIRMED → blackjack once.
 * Removing a physical card clears vision tracking only — never the game hand.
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
    if (!t || !t.instances.length) {
      return { phase: 'EMPTY', display: '…', codes: [] };
    }
    const live = t.instances.filter((i) => i.missStreak < this.cfg.removeAfterMisses);
    const codes = live
      .filter((i) => i.confirmedLabel)
      .map((i) => i.confirmedLabel!);
    if (codes.length) {
      return {
        phase: t.phase === 'CONFIRMED' ? 'CONFIRMED' : 'STABLE',
        display: codes.map(prettyCardCode).join(' '),
        codes,
      };
    }
    const anyVotes = live.some((i) => i.window.some((o) => o.label));
    if (t.phase === 'UNKNOWN') {
      return { phase: 'UNKNOWN', display: 'IDENTITY_UNKNOWN', codes: [] };
    }
    if (anyVotes || live.length) {
      return { phase: 'IDENTIFYING', display: 'IDENTIFYING', codes: [] };
    }
    return { phase: 'IDENTIFYING', display: 'IDENTIFYING', codes: [] };
  }

  prettyOf(zone: ZoneKey): string {
    return this.view(zone).display;
  }

  cardsOf(zone: ZoneKey): string[] {
    return this.view(zone).codes;
  }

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
      t = { instances: [], nextSeq: 1, phase: 'EMPTY' };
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
      if (h.confidence < this.cfg.voteConf) continue;
      const z = h.zone as ZoneKey;
      const list = byZone.get(z) ?? [];
      list.push(h);
      byZone.set(z, list);
    }

    for (const { zone, rect: zoneRect } of presentZones) {
      const t = this.trackOf(zone);
      const zh = (byZone.get(zone) ?? []).filter((h) =>
        bboxMostlyInZone(h.bbox, zoneRect),
      );

      // --- Match detections ↔ instances by IoU (multi-card) ---
      const usedHits = new Set<number>();
      const matched = new Set<string>();

      for (const inst of t.instances) {
        let bestIdx = -1;
        let bestIoU = 0;
        for (let i = 0; i < zh.length; i++) {
          if (usedHits.has(i)) continue;
          const v = iou(inst.bbox, zh[i].bbox);
          if (v > bestIoU) {
            bestIoU = v;
            bestIdx = i;
          }
        }
        if (bestIdx >= 0 && bestIoU >= this.cfg.matchIoU) {
          usedHits.add(bestIdx);
          matched.add(inst.id);
          const h = zh[bestIdx];
          inst.bbox = { ...h.bbox };
          inst.missStreak = 0;
          this.pushObs(inst, {
            label: h.label,
            conf: h.confidence,
            bbox: { ...h.bbox },
          });
        } else {
          inst.missStreak += 1;
          this.pushObs(inst, { label: null, conf: 0, bbox: null });
        }
      }

      // New physical boxes → new card instances
      for (let i = 0; i < zh.length; i++) {
        if (usedHits.has(i)) continue;
        const h = zh[i];
        const id = `${zoneLabel(zone)}_CARD_${String(t.nextSeq++).padStart(3, '0')}`;
        const inst: CardInstance = {
          id,
          bbox: { ...h.bbox },
          window: [],
          confirmedLabel: null,
          injected: false,
          missStreak: 0,
        };
        this.pushObs(inst, {
          label: h.label,
          conf: h.confidence,
          bbox: { ...h.bbox },
        });
        t.instances.push(inst);
        matched.add(inst.id);
      }

      // Drop vanished instances — also remove from blackjack so re-place can re-add
      const vanished = t.instances.filter(
        (i) => i.missStreak >= this.cfg.removeAfterMisses,
      );
      t.instances = t.instances.filter(
        (i) => i.missStreak < this.cfg.removeAfterMisses,
      );
      for (const inst of vanished) {
        if (inst.injected && inst.confirmedLabel) {
          this.uninject(sessionId, zone, inst.confirmedLabel);
        }
      }

      let confirmedNew: string | null = null;
      let phaseChanged = false;
      if (vanished.some((i) => i.injected && i.confirmedLabel)) {
        phaseChanged = true;
      }

      for (const inst of t.instances) {
        if (inst.confirmedLabel) continue;
        const decision = this.decideInstance(inst);
        if (decision.kind === 'confirm') {
          inst.confirmedLabel = decision.label;
          if (!inst.injected) {
            inst.injected = true;
            this.inject(sessionId, zone, decision.label, decision.conf);
            confirmedNew = decision.label;
          }
          t.phase = 'CONFIRMED';
          phaseChanged = true;
        } else if (decision.kind === 'unknown') {
          if (t.phase !== 'UNKNOWN' && !t.instances.some((x) => x.confirmedLabel)) {
            t.phase = 'UNKNOWN';
            phaseChanged = true;
          }
        } else if (decision.kind === 'identifying') {
          if (
            t.phase !== 'IDENTIFYING' &&
            t.phase !== 'CONFIRMED' &&
            t.phase !== 'STABLE'
          ) {
            t.phase = 'IDENTIFYING';
            phaseChanged = true;
          }
        }
      }

      if (t.instances.some((i) => i.confirmedLabel)) {
        t.phase = confirmedNew ? 'CONFIRMED' : 'STABLE';
      } else if (!t.instances.length) {
        t.phase = 'EMPTY';
      }

      if (confirmedNew || phaseChanged) {
        onUpdate(zone, this.view(zone), confirmedNew);
      }
    }
  }

  private pushObs(inst: CardInstance, obs: FrameObs): void {
    inst.window.push(obs);
    if (inst.window.length > this.cfg.windowSize) inst.window.shift();
  }

  private decideInstance(
    inst: CardInstance,
  ):
    | { kind: 'confirm'; label: string; conf: number }
    | { kind: 'identifying' }
    | { kind: 'unknown' }
    | { kind: 'empty' } {
    const hits = inst.window.filter(
      (o) => o.label && o.conf >= this.cfg.voteConf,
    );
    if (!hits.length) {
      return inst.window.length ? { kind: 'identifying' } : { kind: 'empty' };
    }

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

    if (second && second.n >= best.n - 1 && second.n >= 2) {
      return { kind: 'unknown' };
    }
    if (second && second.n >= Math.ceil(need * 0.66) && best.n < need) {
      return { kind: 'identifying' };
    }

    if (best.bboxes.length >= 2) {
      for (let i = 1; i < best.bboxes.length; i++) {
        if (iou(best.bboxes[i - 1], best.bboxes[i]) < this.cfg.minIoU) {
          return { kind: 'identifying' };
        }
      }
    }

    if (best.n < need) {
      return avgConf >= this.cfg.voteConf
        ? { kind: 'identifying' }
        : { kind: 'unknown' };
    }

    if (avgConf < this.cfg.confirmConf && best.confMax < this.cfg.confirmConf) {
      return { kind: 'unknown' };
    }

    const recentSame = [...hits].reverse().filter((o) => o.label === bestLabel);
    if (recentSame.length < need) return { kind: 'identifying' };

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
  ): void {
    const parsed = parseCode(label);
    if (!parsed) return;
    void submitCardIdentified(
      sessionId.toUpperCase(),
      zone,
      parsed,
      conf,
      'VISION',
    );
  }

  private uninject(sessionId: string, zone: ZoneKey, label: string): void {
    const parsed = parseCode(label);
    if (!parsed) return;
    void removeDetectedCard(sessionId.toUpperCase(), zone, parsed);
  }
}

function parseCode(
  label: string,
): { rank: string; suit: 'SPADES' | 'HEARTS' | 'DIAMONDS' | 'CLUBS' } | null {
  const m = label.match(/^(10|[A2-9JQK])([SHDC])$/);
  if (!m) return null;
  const suitMap = {
    S: 'SPADES',
    H: 'HEARTS',
    D: 'DIAMONDS',
    C: 'CLUBS',
  } as const;
  return { rank: m[1], suit: suitMap[m[2] as keyof typeof suitMap] };
}

function zoneLabel(z: ZoneKey): string {
  if (z === 'DEALER') return 'BANK';
  if (z === 'PLAYER_1') return 'P1';
  if (z === 'PLAYER_2') return 'P2';
  return 'P3';
}

/** Accept card if its center is in the zone, or enough of the box overlaps (edge cards). */
function bboxMostlyInZone(box: Rect, zone: Rect): boolean {
  const cx = box.x + box.w / 2;
  const cy = box.y + box.h / 2;
  if (
    cx >= zone.x &&
    cx <= zone.x + zone.w &&
    cy >= zone.y &&
    cy <= zone.y + zone.h
  ) {
    return true;
  }
  const x1 = Math.max(box.x, zone.x);
  const y1 = Math.max(box.y, zone.y);
  const x2 = Math.min(box.x + box.w, zone.x + zone.w);
  const y2 = Math.min(box.y + box.h, zone.y + zone.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const area = Math.max(1, box.w * box.h);
  return inter / area >= 0.28;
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
