import { describe, expect, it } from 'vitest';
import { ZonePresenceTracker } from './zonePresence.js';

function makeFrame(
  w: number,
  h: number,
  fill: (x: number, y: number) => [number, number, number],
): ImageData {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b] = fill(x, y);
      const i = (y * w + x) * 4;
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = 255;
    }
  }
  return { data, width: w, height: h, colorSpace: 'srgb' } as ImageData;
}

describe('ZonePresenceTracker', () => {
  it('stays ABSENT on empty felt (no false CARD_PRESENT)', () => {
    const W = 240;
    const H = 200;
    const rect = { x: 20, y: 20, w: 200, h: 160 };
    // Felt with faint markings / noise — must NOT trigger card
    const empty = makeFrame(W, H, (x, y) => {
      const n = ((x * 13 + y * 7) % 5) - 2;
      return [28 + n, 95 + n, 42 + n];
    });
    // Slight global brightness drift
    const brighter = makeFrame(W, H, (x, y) => {
      const n = ((x * 13 + y * 7) % 5) - 2;
      return [36 + n, 103 + n, 50 + n];
    });

    const tracker = new ZonePresenceTracker({ confirmFrames: 4, clearFrames: 4 });
    expect(tracker.captureBaselines(empty, [{ zone: 'PLAYER_1', rect }])).toBe(1);

    for (let i = 0; i < 10; i++) {
      const s = tracker.update(i % 2 === 0 ? empty : brighter);
      expect(s[0].present).toBe(false);
      expect(s[0].phase).toBe('ABSENT');
    }
  });

  it('goes ABSENT → PRESENT for a real card-sized blob, then back', () => {
    const W = 240;
    const H = 200;
    const rect = { x: 20, y: 20, w: 200, h: 160 };
    const empty = makeFrame(W, H, () => [25, 90, 40]);
    // Card-like bright rectangle inside the INNER ROI (outside 12% border)
    const withCard = makeFrame(W, H, (x, y) => {
      if (x >= 70 && x < 170 && y >= 55 && y < 155) return [240, 238, 232];
      return [25, 90, 40];
    });

    const tracker = new ZonePresenceTracker({
      confirmFrames: 4,
      clearFrames: 4,
    });
    expect(tracker.captureBaselines(empty, [{ zone: 'PLAYER_1', rect }])).toBe(1);

    for (let i = 0; i < 4; i++) {
      expect(tracker.update(empty)[0].present).toBe(false);
    }

    let present = false;
    for (let i = 0; i < 8; i++) {
      const s = tracker.update(withCard);
      if (s[0].present) present = true;
    }
    expect(present).toBe(true);
    expect(tracker.getSnapshots()[0].phase).toBe('PRESENT');

    let absent = false;
    for (let i = 0; i < 8; i++) {
      const s = tracker.update(empty);
      if (s[0].phase === 'ABSENT') absent = true;
    }
    expect(absent).toBe(true);
  });

  it('rejects thin border-like changes', () => {
    const W = 240;
    const H = 200;
    const rect = { x: 20, y: 20, w: 200, h: 160 };
    const empty = makeFrame(W, H, () => [25, 90, 40]);
    // Only a thin stroke near the outer edge (overlay-like)
    const border = makeFrame(W, H, (x, y) => {
      if (x >= 20 && x < 24 && y >= 20 && y < 180) return [212, 181, 106];
      if (y >= 20 && y < 24 && x >= 20 && x < 220) return [212, 181, 106];
      return [25, 90, 40];
    });

    const tracker = new ZonePresenceTracker({ confirmFrames: 3 });
    tracker.captureBaselines(empty, [{ zone: 'DEALER', rect }]);
    for (let i = 0; i < 8; i++) {
      const s = tracker.update(border);
      expect(s[0].present).toBe(false);
      expect(s[0].phase).not.toBe('PRESENT');
    }
  });
});
