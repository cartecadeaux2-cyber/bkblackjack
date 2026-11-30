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
  it('goes ABSENT → PRESENT when a card appears, then back to ABSENT', () => {
    const W = 200;
    const H = 160;
    const rect = { x: 40, y: 30, w: 120, h: 100 };
    const empty = makeFrame(W, H, () => [25, 90, 40]);
    const withCard = makeFrame(W, H, (x, y) => {
      if (x >= 55 && x < 145 && y >= 40 && y < 120) return [235, 235, 230];
      return [25, 90, 40];
    });

    const tracker = new ZonePresenceTracker({
      enterScore: 10,
      exitScore: 6,
      confirmFrames: 3,
      clearFrames: 3,
    });
    expect(
      tracker.captureBaselines(empty, [{ zone: 'PLAYER_1', rect }]),
    ).toBe(1);

    // empty → stay ABSENT
    for (let i = 0; i < 3; i++) {
      const s = tracker.update(empty);
      expect(s[0].present).toBe(false);
      expect(s[0].phase).toBe('ABSENT');
    }

    // place card → CANDIDATE then PRESENT
    let present = false;
    for (let i = 0; i < 5; i++) {
      const s = tracker.update(withCard);
      if (s[0].present) present = true;
    }
    expect(present).toBe(true);
    expect(tracker.getSnapshots()[0].phase).toBe('PRESENT');
    expect(tracker.getSnapshots()[0].score).toBeGreaterThan(10);

    // remove card → ABSENT
    let absent = false;
    for (let i = 0; i < 6; i++) {
      const s = tracker.update(empty);
      if (s[0].phase === 'ABSENT' && !s[0].present) absent = true;
    }
    expect(absent).toBe(true);
  });
});
