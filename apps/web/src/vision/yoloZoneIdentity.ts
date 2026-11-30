import type { ZoneId } from '@bk/shared';
import type { Rect } from '@bk/vision';
import { YoloCardModel, prettyCardCode, type YoloCardHit } from './yoloCards';
import { submitCardIdentified, type VisionZoneKey } from './visionApi';

type ZoneKey = VisionZoneKey;

/**
 * Per-zone YOLO identity with anti-flicker.
 * Presence (EMPTY / CARD_PRESENT) stays in ZonePresenceTracker —
 * this only maps PRESENT zones → card codes → blackjack inject.
 */
export class YoloZoneIdentity {
  readonly model = new YoloCardModel({ confThr: 0.22, iouThr: 0.45 });
  private busy = false;
  private votes = new Map<string, Map<string, { n: number; conf: number }>>();
  private committed = new Map<ZoneKey, string[]>();
  private lastInferMs = 0;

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
    this.votes.delete(zone);
    this.committed.delete(zone);
  }

  clearAll(): void {
    this.votes.clear();
    this.committed.clear();
  }

  cardsOf(zone: ZoneKey): string[] {
    return this.committed.get(zone) ?? [];
  }

  prettyOf(zone: ZoneKey): string {
    const cards = this.cardsOf(zone);
    if (!cards.length) return '…';
    return cards.map(prettyCardCode).join(' ');
  }

  /**
   * Non-blocking: skip if previous infer still running.
   * Only pass zones that are CARD_PRESENT (or REMOVING).
   */
  tryInfer(
    frame: ImageData,
    presentZones: Array<{ zone: ZoneKey; rect: Rect }>,
    sessionId: string,
    onUpdate: (zone: ZoneKey, cardsPretty: string, added: string | null) => void,
  ): void {
    if (this.busy || !this.model.ready || !presentZones.length) return;
    this.busy = true;
    void this.run(frame, presentZones, sessionId, onUpdate).finally(() => {
      this.busy = false;
    });
  }

  private async run(
    frame: ImageData,
    presentZones: Array<{ zone: ZoneKey; rect: Rect }>,
    sessionId: string,
    onUpdate: (zone: ZoneKey, cardsPretty: string, added: string | null) => void,
  ): Promise<void> {
    const hits = await this.model.detectZones(
      frame,
      presentZones.map((z) => ({ zone: z.zone as ZoneId, rect: z.rect })),
    );
    this.lastInferMs = this.model.getLastDebug()?.inferenceMs ?? 0;

    const byZone = new Map<ZoneKey, YoloCardHit[]>();
    for (const h of hits) {
      if (!h.zone) continue;
      const z = h.zone as ZoneKey;
      const list = byZone.get(z) ?? [];
      list.push(h);
      byZone.set(z, list);
    }

    for (const { zone } of presentZones) {
      const zh = byZone.get(zone) ?? [];
      // Keep previous cards if this frame has no hit (anti-flicker)
      if (!zh.length) continue;

      let zoneVotes = this.votes.get(zone);
      if (!zoneVotes) {
        zoneVotes = new Map();
        this.votes.set(zone, zoneVotes);
      }

      // Best hit per unique label this frame
      const best = new Map<string, number>();
      for (const h of zh) {
        const prev = best.get(h.label) ?? 0;
        if (h.confidence > prev) best.set(h.label, h.confidence);
      }

      for (const [label, conf] of best) {
        const cur = zoneVotes.get(label) ?? { n: 0, conf: 0 };
        cur.n += 1;
        cur.conf = Math.max(cur.conf, conf);
        zoneVotes.set(label, cur);

        const confirm = cur.n >= 2 || cur.conf >= 0.55;
        if (!confirm) continue;

        const list = this.committed.get(zone) ?? [];
        if (list.includes(label)) continue;

        list.push(label);
        this.committed.set(zone, list);

        const m = label.match(/^(10|[A2-9JQK])([SHDC])$/);
        if (m) {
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
            cur.conf,
            'VISION',
          );
        }

        onUpdate(zone, this.prettyOf(zone), label);
      }
    }
  }
}
