import { describe, expect, it } from 'vitest';
import { parseVisionJson, validateVisionPayload } from './schema.js';

describe('vision schema', () => {
  it('parses AH', () => {
    const r = parseVisionJson(
      JSON.stringify({
        zone: 'PLAYER_1',
        status: 'cards',
        cards: [{ rank: 'A', suit: 'H', confidence: 0.96 }],
        confidence: 0.96,
      }),
      'PLAYER_1',
      'test',
      'test',
    );
    expect(r.cards[0].code).toBe('AH');
    expect(r.status).toBe('cards');
  });

  it('empty table', () => {
    const r = validateVisionPayload(
      { status: 'empty', cards: [], confidence: 0.98 },
      'DEALER',
      't',
      't',
    );
    expect(r.cards).toEqual([]);
    expect(r.status).toBe('empty');
  });

  it('accepts flat rank/suit JSON', () => {
    const r = parseVisionJson(
      JSON.stringify({ rank: 'Q', suit: 'CLUBS', confidence: 0.96 }),
      'PLAYER_1',
      't',
      't',
    );
    expect(r.cards[0].code).toBe('QC');
    expect(r.status).toBe('cards');
  });

  it('maps French Dame D + clubs → QC', () => {
    const r = parseVisionJson(
      JSON.stringify({
        status: 'cards',
        cards: [{ rank: 'D', suit: 'C', confidence: 0.93 }],
        confidence: 0.93,
      }),
      'PLAYER_1',
      't',
      't',
    );
    expect(r.cards[0].code).toBe('QC');
    expect(r.cards[0].rank).toBe('Q');
  });

  it('rejects invented junk into unclear/empty', () => {
    const r = parseVisionJson(
      '{"status":"cards","cards":[{"rank":"Z","suit":"X"}],"confidence":0.9}',
      'PLAYER_2',
      't',
      't',
    );
    expect(r.cards).toEqual([]);
    expect(r.status).toBe('unclear');
  });
});
