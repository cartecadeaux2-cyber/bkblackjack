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
  display: string;
  codes: string[];
}

interface FrameObs {
  label: string | null;
  conf: number;
  bbox: Rect | null;
}

/**
 * One physical card tracked by bbox inside a zone.
 * id = cardInstanceId (P1_CARD_001…). ownerZone is locked forever.
 */
interface CardInstance {
  id: string;
  ownerZone: ZoneKey;
  bbox: Rect;
  window: FrameObs[];
  /** Locked forever once confirmed — never reclassified from a single frame */
  confirmedLabel: string | null;
  /** DEALER hole: present but face-down — shows as ?? , never invents rank */
  faceDown: boolean;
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
  /** Max center distance as fraction of mean box size for SAME CARD */
  matchCenterFrac: number;
  mediumExtraHits: number;
  mediumConfMax: number;
  /** Frames without a matching bbox before vision drops an unconfirmed instance */
  removeAfterMisses: number;
}

const DEFAULTS: YoloIdentityConfig = {
  detectConf: 0.25,
  voteConf: 0.36,
  confirmConf: 0.44,
  confirmHits: 4,
  windowSize: 9,
  minIoU: 0.25,
  matchIoU: 0.22,
  matchCenterFrac: 0.55,
  mediumExtraHits: 2,
  mediumConfMax: 0.58,
  removeAfterMisses: 5,
};

/** Ranks that YOLO often swaps — need a clearer vote margin */
const CONFUSABLE_RANKS: Array<[string, string]> = [
  ['6', '8'],
  ['8', '9'],
  ['6', '9'],
  ['7', 'A'],
  ['2', '7'],
  ['5', '6'],
  ['4', 'A'],
];

function ranksConfused(labelA: string, labelB: string): boolean {
  const ra = labelA.replace(/[SHDC]$/, '');
  const rb = labelB.replace(/[SHDC]$/, '');
  if (ra === rb) return false;
  return CONFUSABLE_RANKS.some(
    ([x, y]) => (ra === x && rb === y) || (ra === y && rb === x),
  );
}

/**
 * Presence stays in ZonePresenceTracker.
 * Here: multi-card bbox instances → confirm → CARD_CONFIRMED → blackjack once.
 *
 * Reliability rules (additive):
 * - cardInstanceId + ownerZone locked after create
 * - zone from bbox CENTER vs calibrations (never migrate confirmed cards)
 * - spatial tracking absorbs small X/Y/size jitter
 * - confirmed label never flips on a single bad frame
 * - UNKNOWN / low conf never injects
 */
export class YoloZoneIdentity {
  readonly model: YoloCardModel;
  private cfg: YoloIdentityConfig;
  private busy = false;
  private tracks = new Map<ZoneKey, ZoneTrack>();
  private zoneRects = new Map<ZoneKey, Rect>();
  private lastInferMs = 0;
  /** Latest frame waiting while an infer is in flight — never drop arrivals */
  private pending: {
    frame: ImageData;
    presentZones: Array<{ zone: ZoneKey; rect: Rect }>;
    sessionId: string;
    onUpdate: (
      zone: ZoneKey,
      view: ZoneIdentityView,
      confirmedNew: string | null,
    ) => void;
    allZones?: Array<{ zone: ZoneKey; rect: Rect }>;
    allowDealerHole: boolean;
    focusZone: ZoneKey | null;
  } | null = null;
  /** Camera wires emitCard(HIDDEN) here — DEALER hole only */
  onHiddenHole: ((trackingId: string) => void) | null = null;
  /** Fired once per cardInstanceId when rank is confirmed (voice + UI) */
  onCardConfirmed:
    | ((cardInstanceId: string, label: string, zone: ZoneKey) => void)
    | null = null;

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
    // Confirmed / face-down cards stay visible even while temporarily occluded
    const live = t.instances.filter(
      (i) =>
        i.confirmedLabel ||
        i.faceDown ||
        i.injected ||
        i.missStreak < this.cfg.removeAfterMisses,
    );
    const codes: string[] = [];
    for (const i of live) {
      if (i.faceDown) codes.push('??');
      else if (i.confirmedLabel) codes.push(i.confirmedLabel);
    }
    if (codes.length) {
      return {
        phase: t.phase === 'CONFIRMED' ? 'CONFIRMED' : 'STABLE',
        display: codes
          .map((c) => (c === '??' ? '??' : prettyCardCode(c)))
          .join(' '),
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
    /** All calibrated zones — used for center→zone ownership (anti P1→P2 steal) */
    allZones?: Array<{ zone: ZoneKey; rect: Rect }>,
    /** When true, DEALER may confirm a second unlabeled card as face-down hole (??) */
    allowDealerHole?: boolean,
    /** Prefer refining this zone first (active seat / deal target) */
    focusZone?: ZoneKey | null,
  ): void {
    if (!this.model.ready || !presentZones.length) return;
    // While busy: keep ONLY the latest frame (arrival reactivity, no dropped cards)
    if (this.busy) {
      this.pending = {
        frame,
        presentZones,
        sessionId,
        onUpdate,
        allZones,
        allowDealerHole: allowDealerHole === true,
        focusZone: focusZone ?? null,
      };
      return;
    }
    this.busy = true;
    void this.run(
      frame,
      presentZones,
      sessionId,
      onUpdate,
      allZones,
      allowDealerHole === true,
      focusZone ?? null,
    ).finally(() => {
      this.busy = false;
      const next = this.pending;
      this.pending = null;
      if (next) {
        this.tryInfer(
          next.frame,
          next.presentZones,
          next.sessionId,
          next.onUpdate,
          next.allZones,
          next.allowDealerHole,
          next.focusZone,
        );
      }
    });
  }

  /** Presence-only hole: card present, face down, rank unknown → ?? */
  markDealerHiddenHole(): ZoneIdentityView {
    const t = this.trackOf('DEALER');
    if (!t.instances.some((i) => i.faceDown)) {
      const id = `${zoneLabel('DEALER')}_CARD_${String(t.nextSeq++).padStart(3, '0')}`;
      t.instances.push({
        id,
        ownerZone: 'DEALER',
        bbox: { x: 0, y: 0, w: 1, h: 1 },
        window: [],
        confirmedLabel: null,
        faceDown: true,
        injected: true,
        missStreak: 0,
      });
      t.phase = 'STABLE';
    }
    return this.view('DEALER');
  }

  hasDealerHiddenHole(): boolean {
    const t = this.tracks.get('DEALER');
    return !!t?.instances.some((i) => i.faceDown && i.injected);
  }

  private trackOf(zone: ZoneKey): ZoneTrack {
    let t = this.tracks.get(zone);
    if (!t) {
      t = { instances: [], nextSeq: 1, phase: 'EMPTY' };
      this.tracks.set(zone, t);
    }
    return t;
  }

  private rememberRects(
    presentZones: Array<{ zone: ZoneKey; rect: Rect }>,
    allZones?: Array<{ zone: ZoneKey; rect: Rect }>,
  ): void {
    for (const z of allZones ?? presentZones) {
      this.zoneRects.set(z.zone, z.rect);
    }
    for (const z of presentZones) {
      this.zoneRects.set(z.zone, z.rect);
    }
  }

  /** Zone whose calibrated rect contains the bbox center — primary ownership. */
  private zoneForCenter(box: Rect): ZoneKey | null {
    const cx = box.x + box.w / 2;
    const cy = box.y + box.h / 2;
    for (const [zone, rect] of this.zoneRects) {
      if (pointInRect(cx, cy, rect)) return zone;
    }
    return null;
  }

  /**
   * A CONFIRMED card can never change owner zone.
   * If a hit spatially matches a locked instance elsewhere → that owner claims it.
   */
  private findLockedClaim(
    hit: YoloCardHit,
    preferZone?: ZoneKey,
  ): { zone: ZoneKey; inst: CardInstance } | null {
    let best: { zone: ZoneKey; inst: CardInstance; score: number } | null =
      null;
    for (const [zone, t] of this.tracks) {
      for (const inst of t.instances) {
        if (!inst.confirmedLabel && !inst.injected) continue;
        if (!this.isSameCard(inst.bbox, hit.bbox)) continue;
        const score = matchScore(inst.bbox, hit.bbox);
        if (!best || score > best.score) {
          best = { zone, inst, score };
        }
      }
    }
    if (!best) return null;
    // Prefer staying on preferZone if it already owns a locked match
    if (preferZone && best.zone !== preferZone) {
      const local = this.tracks.get(preferZone);
      if (local) {
        for (const inst of local.instances) {
          if (!inst.confirmedLabel && !inst.injected) continue;
          if (this.isSameCard(inst.bbox, hit.bbox)) {
            return { zone: preferZone, inst };
          }
        }
      }
    }
    return { zone: best.zone, inst: best.inst };
  }

  private isSameCard(a: Rect, b: Rect): boolean {
    if (iou(a, b) >= this.cfg.matchIoU) return true;
    const acx = a.x + a.w / 2;
    const acy = a.y + a.h / 2;
    const bcx = b.x + b.w / 2;
    const bcy = b.y + b.h / 2;
    const dist = Math.hypot(acx - bcx, acy - bcy);
    const scale = Math.max(
      24,
      0.5 * ((a.w + a.h) / 2 + (b.w + b.h) / 2),
    );
    if (dist > scale * this.cfg.matchCenterFrac) return false;
    const areaA = Math.max(1, a.w * a.h);
    const areaB = Math.max(1, b.w * b.h);
    const sizeRatio = Math.max(areaA, areaB) / Math.min(areaA, areaB);
    return sizeRatio <= 2.8;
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
    allZones?: Array<{ zone: ZoneKey; rect: Rect }>,
    allowDealerHole = false,
    focusZone: ZoneKey | null = null,
  ): Promise<void> {
    this.rememberRects(presentZones, allZones);

    // Focus zone first — same detections, just process order
    const orderedPresent = [...presentZones].sort((a, b) => {
      if (a.zone === focusZone) return -1;
      if (b.zone === focusZone) return 1;
      return 0;
    });

    const hits = await this.model.detectZones(
      frame,
      orderedPresent.map((z) => ({ zone: z.zone as ZoneId, rect: z.rect })),
    );
    this.lastInferMs = this.model.getLastDebug()?.inferenceMs ?? 0;

    // Re-home every hit by bbox CENTER → calibrated zone (crop tag is not trusted)
    const byZone = new Map<ZoneKey, YoloCardHit[]>();
    for (const h of hits) {
      if (h.confidence < this.cfg.voteConf) continue;
      if (!h.label) continue;

      const centerZone = this.zoneForCenter(h.bbox);
      if (!centerZone) continue;

      // Crop said P2 but center is in P1 → keep P1 (never migrate)
      const cropZone = (h.zone as ZoneKey | null) ?? centerZone;
      const locked = this.findLockedClaim(h, centerZone);
      if (locked) {
        // Confirmed card stays in its owner zone — never reclassify to cropZone
        if (locked.zone !== centerZone && locked.zone !== cropZone) {
          // Hit is the locked card seen from a neighbor crop — ignore for other zones
          const list = byZone.get(locked.zone) ?? [];
          list.push({ ...h, zone: locked.zone as ZoneId });
          byZone.set(locked.zone, list);
          continue;
        }
        if (locked.zone !== centerZone) {
          const list = byZone.get(locked.zone) ?? [];
          list.push({ ...h, zone: locked.zone as ZoneId });
          byZone.set(locked.zone, list);
          continue;
        }
      }

      // Strict: only the zone that contains the center may receive a new/unclaimed hit
      const owner = locked?.zone ?? centerZone;
      const list = byZone.get(owner) ?? [];
      list.push({ ...h, zone: owner as ZoneId });
      byZone.set(owner, list);
    }

    // Update tracks for present zones + any zone that received remapped hits
    const zonesToProcess = new Set<ZoneKey>(orderedPresent.map((z) => z.zone));
    for (const z of byZone.keys()) zonesToProcess.add(z);
    const processOrder = [...zonesToProcess].sort((a, b) => {
      if (a === focusZone) return -1;
      if (b === focusZone) return 1;
      return 0;
    });

    let refineBudget = 2; // max tight card crops per frame (perf)

    for (const zone of processOrder) {
      const zoneRect = this.zoneRects.get(zone);
      if (!zoneRect) continue;
      const t = this.trackOf(zone);
      const zh = (byZone.get(zone) ?? []).filter((h) => {
        // Extra safety: center must sit in this zone OR hit is refreshing a locked local card
        const cz = this.zoneForCenter(h.bbox);
        if (cz === zone) return true;
        return t.instances.some(
          (inst) =>
            (inst.confirmedLabel || inst.injected) &&
            this.isSameCard(inst.bbox, h.bbox),
        );
      });

      const usedHits = new Set<number>();
      const matched = new Set<string>();

      // Match existing instances first (prefer locked / older)
      const ordered = [...t.instances].sort((a, b) => {
        const la = a.confirmedLabel || a.injected ? 1 : 0;
        const lb = b.confirmedLabel || b.injected ? 1 : 0;
        return lb - la;
      });

      for (const inst of ordered) {
        let bestIdx = -1;
        let bestScore = 0;
        for (let i = 0; i < zh.length; i++) {
          if (usedHits.has(i)) continue;
          if (!this.isSameCard(inst.bbox, zh[i].bbox)) continue;
          const s = matchScore(inst.bbox, zh[i].bbox);
          if (s > bestScore) {
            bestScore = s;
            bestIdx = i;
          }
        }
        if (bestIdx >= 0) {
          usedHits.add(bestIdx);
          matched.add(inst.id);
          const h = zh[bestIdx];
          inst.bbox = { ...h.bbox };
          inst.missStreak = 0;
          // Confirmed label is immutable — still record obs for debug, never overwrite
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

      // New physical boxes → new card instances (never if claimed elsewhere / locked match)
      for (let i = 0; i < zh.length; i++) {
        if (usedHits.has(i)) continue;
        const h = zh[i];

        const foreign = this.findLockedClaim(h, zone);
        if (foreign && foreign.zone !== zone) {
          // Neighbor crop saw a card that already belongs elsewhere — drop
          continue;
        }

        // Same zone: if spatially near any existing instance we missed, skip create
        if (
          t.instances.some(
            (inst) =>
              !matched.has(inst.id) && this.isSameCard(inst.bbox, h.bbox),
          )
        ) {
          continue;
        }

        const centerZone = this.zoneForCenter(h.bbox);
        if (centerZone && centerZone !== zone) continue;

        const id = `${zoneLabel(zone)}_CARD_${String(t.nextSeq++).padStart(3, '0')}`;
        const inst: CardInstance = {
          id,
          ownerZone: zone,
          bbox: { ...h.bbox },
          window: [],
          confirmedLabel: null,
          faceDown: false,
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

      // Unconfirmed only: drop after misses.
      // Confirmed/injected: TEMPORARILY_NOT_VISIBLE — never uninject on occlusion.
      const vanished = t.instances.filter(
        (i) =>
          !i.confirmedLabel &&
          !i.injected &&
          i.missStreak >= this.cfg.removeAfterMisses,
      );
      t.instances = t.instances.filter((i) => {
        if (i.confirmedLabel || i.injected) return true;
        return i.missStreak < this.cfg.removeAfterMisses;
      });

      let confirmedNew: string | null = null;
      let phaseChanged = false;
      if (vanished.length) phaseChanged = true;

      for (const inst of t.instances) {
        // Never re-decide a confirmed / face-down card
        if (inst.confirmedLabel || inst.faceDown) continue;

        // Tight crop re-read for unconfirmed cards (esp. focus zone)
        if (
          refineBudget > 0 &&
          inst.missStreak === 0 &&
          inst.bbox.w > 8 &&
          (zone === focusZone || !focusZone || refineBudget > 1)
        ) {
          refineBudget -= 1;
          const refined = await this.model.refineCardCrop(
            frame,
            inst.bbox,
            zone as ZoneId,
          );
          if (refined && refined.confidence >= this.cfg.voteConf) {
            inst.bbox = { ...refined.bbox };
            this.pushObs(inst, {
              label: refined.label,
              conf: refined.confidence,
              bbox: { ...refined.bbox },
            });
          }
        }

        const decision = this.decideInstance(inst);
        if (decision.kind === 'confirm') {
          inst.confirmedLabel = decision.label;
          if (!inst.injected) {
            inst.injected = true;
            this.inject(
              sessionId,
              zone,
              decision.label,
              decision.conf,
              inst.id,
            );
            this.onCardConfirmed?.(inst.id, decision.label, zone);
            confirmedNew = decision.label;
          }
          t.phase = 'CONFIRMED';
          phaseChanged = true;
        } else if (
          allowDealerHole &&
          zone === 'DEALER' &&
          t.instances.some((x) => x.confirmedLabel) &&
          !t.instances.some((x) => x.faceDown) &&
          inst.missStreak === 0 &&
          inst.window.length >= Math.max(3, this.cfg.confirmHits - 1)
        ) {
          // Second banque card present but no stable rank → face-down hole (??)
          const labeled = inst.window.filter(
            (o) => o.label && o.conf >= this.cfg.voteConf,
          ).length;
          if (labeled <= 1) {
            inst.faceDown = true;
            inst.injected = true;
            confirmedNew = '??';
            t.phase = 'STABLE';
            phaseChanged = true;
            this.injectHidden(sessionId, inst.id);
          }
        } else if (decision.kind === 'unknown') {
          if (
            t.phase !== 'UNKNOWN' &&
            !t.instances.some((x) => x.confirmedLabel || x.faceDown)
          ) {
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

      if (t.instances.some((i) => i.confirmedLabel || i.faceDown)) {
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

    const secondLabel = ranked[1]?.[0];
    const confused =
      secondLabel && ranksConfused(bestLabel, secondLabel) ? true : false;
    const needVotes = confused ? need + 2 : need;

    if (second && second.n >= best.n - 1 && second.n >= 2) {
      return { kind: confused ? 'identifying' : 'unknown' };
    }
    if (confused && second && second.n >= 2 && best.n < second.n + 2) {
      return { kind: 'identifying' };
    }
    if (second && second.n >= Math.ceil(needVotes * 0.66) && best.n < needVotes) {
      return { kind: 'identifying' };
    }

    if (best.bboxes.length >= 2) {
      for (let i = 1; i < best.bboxes.length; i++) {
        if (iou(best.bboxes[i - 1], best.bboxes[i]) < this.cfg.minIoU) {
          return { kind: 'identifying' };
        }
      }
    }

    if (best.n < needVotes) {
      return avgConf >= this.cfg.voteConf
        ? { kind: 'identifying' }
        : { kind: 'unknown' };
    }

    if (avgConf < this.cfg.confirmConf && best.confMax < this.cfg.confirmConf) {
      return { kind: 'unknown' };
    }

    const recentSame = [...hits].reverse().filter((o) => o.label === bestLabel);
    if (recentSame.length < needVotes) return { kind: 'identifying' };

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
    _cardInstanceId: string,
  ): void {
    const parsed = parseCode(label);
    if (!parsed) return;
    // Engine still receives zone+card; instance id is tracking-local (additive)
    void submitCardIdentified(
      sessionId.toUpperCase(),
      zone,
      parsed,
      conf,
      'VISION',
    );
  }

  private injectHidden(_sessionId: string, trackingId: string): void {
    this.onHiddenHole?.(trackingId);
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

function pointInRect(x: number, y: number, zone: Rect): boolean {
  return (
    x >= zone.x &&
    x <= zone.x + zone.w &&
    y >= zone.y &&
    y <= zone.y + zone.h
  );
}

function matchScore(a: Rect, b: Rect): number {
  const i = iou(a, b);
  const acx = a.x + a.w / 2;
  const acy = a.y + a.h / 2;
  const bcx = b.x + b.w / 2;
  const bcy = b.y + b.h / 2;
  const dist = Math.hypot(acx - bcx, acy - bcy);
  const scale = Math.max(24, 0.5 * ((a.w + a.h) / 2 + (b.w + b.h) / 2));
  const center = Math.max(0, 1 - dist / (scale * 1.2));
  return i * 0.65 + center * 0.35;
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
