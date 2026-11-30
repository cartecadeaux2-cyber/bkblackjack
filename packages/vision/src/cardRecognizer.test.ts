import { describe, expect, it } from 'vitest';
import {
  IdentificationStabilizer,
  LocalCardRecognizer,
  type CardIdResult,
} from './cardRecognizer.js';

describe('IdentificationStabilizer', () => {
  it('commits after two matching readings', () => {
    const s = new IdentificationStabilizer(2, 0.58);
    const r: CardIdResult = {
      rank: 'Q',
      suit: 'DIAMONDS',
      code: 'QD',
      confidence: 0.8,
      provider: 'local',
      status: 'identified',
    };
    expect(s.push('PLAYER_1', r, 1).committed).toBe(false);
    const second = s.push('PLAYER_1', r, 1);
    expect(second.committed).toBe(true);
    expect(second.code).toBe('QD');
  });

  it('does not invent from unknown', () => {
    const s = new IdentificationStabilizer(2, 0.58);
    const out = s.push('PLAYER_1', {
      rank: null,
      suit: null,
      code: null,
      confidence: 0.2,
      provider: 'local',
      status: 'unknown',
    });
    expect(out.committed).toBe(false);
    expect(out.code).toBeNull();
  });
});

describe('LocalCardRecognizer', () => {
  it('is available and returns unknown on blank image', () => {
    const rec = new LocalCardRecognizer(0.9);
    expect(rec.isAvailable()).toBe(true);
    const data = new Uint8ClampedArray(120 * 160 * 4);
    for (let i = 0; i < data.length; i += 4) {
      data[i] = 40;
      data[i + 1] = 100;
      data[i + 2] = 50;
      data[i + 3] = 255;
    }
    const blank = { data, width: 120, height: 160, colorSpace: 'srgb' } as ImageData;
    const r = rec.recognize(blank);
    expect(r.status).toBe('unknown');
    expect(r.code).toBeNull();
  });
});
