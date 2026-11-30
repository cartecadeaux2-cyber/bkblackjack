import { describe, expect, it } from 'vitest';
import { CardTracker, diffHands, zoneSignature } from './cardTracker.js';
import type { VisionCard, ZoneHandState } from './types.js';

function card(code: string, confidence = 0.9): VisionCard {
  const m = code.match(/^(10|[A2-9JQK])([SHDC])$/)!;
  const suitMap = { S: 'SPADES', H: 'HEARTS', D: 'DIAMONDS', C: 'CLUBS' } as const;
  return {
    rank: m[1] as VisionCard['rank'],
    suit: suitMap[m[2] as keyof typeof suitMap],
    code,
    confidence,
  };
}

function hand(zone: ZoneHandState['zone'], codes: string[]): ZoneHandState {
  return {
    zone,
    status: codes.length ? 'cards' : 'empty',
    cards: codes.map((c) => card(c)),
    confidence: 0.9,
    updatedAt: Date.now(),
  };
}

describe('diffHands', () => {
  it('empty → AH', () => {
    const ev = diffHands(hand('PLAYER_1', []), hand('PLAYER_1', ['AH']));
    expect(ev).toEqual([
      expect.objectContaining({ type: 'CARD_ADDED', card: expect.objectContaining({ code: 'AH' }) }),
    ]);
  });

  it('AH → AH,9C', () => {
    const ev = diffHands(hand('PLAYER_1', ['AH']), hand('PLAYER_1', ['AH', '9C']));
    expect(ev.map((e) => e.type + (e as { card: VisionCard }).card.code)).toEqual([
      'CARD_ADDED9C',
    ]);
  });

  it('AH,9C → AH', () => {
    const ev = diffHands(hand('PLAYER_1', ['AH', '9C']), hand('PLAYER_1', ['AH']));
    expect(ev.map((e) => e.type + (e as { card: VisionCard }).card.code)).toEqual([
      'CARD_REMOVED9C',
    ]);
  });

  it('10S → empty', () => {
    const ev = diffHands(hand('DEALER', ['10S']), hand('DEALER', []));
    expect(ev[0].type).toBe('CARD_REMOVED');
  });
});

describe('CardTracker temporal confirm', () => {
  it('commits after confirmHits readings', () => {
    const t = new CardTracker('ABC', { confirmHits: 1, minConfidence: 0.5 });
    const reading = {
      zone: 'PLAYER_1' as const,
      status: 'cards' as const,
      cards: [card('AH')],
      confidence: 0.95,
      provider: 'test',
      model: 'test',
      latencyMs: 1,
    };
    const ev = t.ingest(reading);
    expect(ev).toHaveLength(1);
    expect(ev[0].type).toBe('CARD_ADDED');
    expect(t.getState().zones.PLAYER_1.cards.map((c) => c.code)).toEqual(['AH']);
  });

  it('ignores flickering unclear', () => {
    const t = new CardTracker('ABC', { confirmHits: 2, minConfidence: 0.5 });
    t.ingest({
      zone: 'PLAYER_1',
      status: 'cards',
      cards: [card('AH')],
      confidence: 0.9,
      provider: 't',
      model: 't',
      latencyMs: 1,
    });
    expect(
      t.ingest({
        zone: 'PLAYER_1',
        status: 'unclear',
        cards: [],
        confidence: 0.2,
        provider: 't',
        model: 't',
        latencyMs: 1,
      }),
    ).toEqual([]);
  });

  it('ignores Gemini empty — never clears committed cards', () => {
    const t = new CardTracker('ABC', { confirmHits: 1, minConfidence: 0.5 });
    t.ingest({
      zone: 'PLAYER_1',
      status: 'cards',
      cards: [card('QC')],
      confidence: 0.95,
      provider: 't',
      model: 't',
      latencyMs: 1,
    });
    expect(
      t.ingest({
        zone: 'PLAYER_1',
        status: 'empty',
        cards: [],
        confidence: 0.9,
        provider: 't',
        model: 't',
        latencyMs: 1,
      }),
    ).toEqual([]);
    expect(t.getState().zones.PLAYER_1.cards.map((c) => c.code)).toEqual(['QC']);
  });

  it('clearZone emits CARD_REMOVED without new ingest', () => {
    const t = new CardTracker('ABC', { confirmHits: 1, minConfidence: 0.5 });
    t.ingest({
      zone: 'PLAYER_1',
      status: 'cards',
      cards: [card('AH')],
      confidence: 0.95,
      provider: 't',
      model: 't',
      latencyMs: 1,
    });
    const ev = t.clearZone('PLAYER_1');
    expect(ev).toEqual([
      expect.objectContaining({ type: 'CARD_REMOVED', card: expect.objectContaining({ code: 'AH' }) }),
    ]);
    expect(t.getState().zones.PLAYER_1.cards).toEqual([]);
    expect(t.clearZone('PLAYER_1')).toEqual([]);
  });
});

describe('zoneSignature', () => {
  it('stable', () => {
    expect(zoneSignature('cards', [card('AH'), card('9C')])).toBe('AH|9C');
    expect(zoneSignature('empty', [])).toBe('empty');
  });
});
