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
      confirmFrames: 3,
      clearFrames: 12,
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

    // Brief empty flashes must NOT clear PRESENT
    for (let i = 0; i < 3; i++) {
      expect(tracker.update(empty)[0].phase).not.toBe('ABSENT');
      expect(tracker.update(withCard)[0].phase).toBe('PRESENT');
    }

    // Long continuous absence → EMPTY (need clearFrames*2 strong empties)
    let absent = false;
    for (let i = 0; i < 40; i++) {
      const s = tracker.update(empty);
      if (s[0].phase === 'ABSENT') absent = true;
    }
    expect(absent).toBe(true);
  });

  it('does not flicker EMPTY while card stays (anti-flicker)', () => {
    const W = 240;
    const H = 200;
    const rect = { x: 20, y: 20, w: 200, h: 160 };
    const empty = makeFrame(W, H, () => [25, 90, 40]);
    const withCard = makeFrame(W, H, (x, y) => {
      if (x >= 70 && x < 170 && y >= 55 && y < 155) return [240, 238, 232];
      return [25, 90, 40];
    });
    // Noisy frame: card still there but slightly darker (should not clear)
    const noisy = makeFrame(W, H, (x, y) => {
      if (x >= 70 && x < 170 && y >= 55 && y < 155) return [200, 198, 190];
      return [28, 92, 42];
    });

    const tracker = new ZonePresenceTracker({ confirmFrames: 3, clearFrames: 12 });
    tracker.captureBaselines(empty, [{ zone: 'PLAYER_2', rect }]);
    for (let i = 0; i < 5; i++) tracker.update(withCard);
    expect(tracker.getSnapshots()[0].phase).toBe('PRESENT');

    for (let i = 0; i < 20; i++) {
      const frame = i % 3 === 0 ? noisy : withCard;
      const s = tracker.update(frame);
      expect(s[0].phase).not.toBe('ABSENT');
      expect(s[0].present || s[0].phase === 'REMOVING' || s[0].phase === 'PRESENT').toBe(
        true,
      );
      // Must not report present=false for locked card sitting still
      if (s[0].phase === 'PRESENT') expect(s[0].present).toBe(true);
    }
  });

  it('stays PRESENT when isCardLike flickers but baseline still differs', () => {
    const W = 240;
    const H = 200;
    const rect = { x: 20, y: 20, w: 200, h: 160 };
    const empty = makeFrame(W, H, () => [25, 90, 40]);
    const withCard = makeFrame(W, H, (x, y) => {
      if (x >= 70 && x < 170 && y >= 55 && y < 155) return [240, 238, 232];
      return [25, 90, 40];
    });
    // Ambiguous frame: soft card-like region — may fail isCardLike geometry,
    // but still far from empty baseline → must NOT go EMPTY
    const soft = makeFrame(W, H, (x, y) => {
      if (x >= 80 && x < 160 && y >= 60 && y < 150) return [160, 155, 148];
      return [30, 94, 44];
    });

    const tracker = new ZonePresenceTracker({ confirmFrames: 3, clearFrames: 12 });
    tracker.captureBaselines(empty, [{ zone: 'PLAYER_2', rect }]);
    for (let i = 0; i < 5; i++) tracker.update(withCard);
    expect(tracker.getSnapshots()[0].phase).toBe('PRESENT');

    for (let i = 0; i < 30; i++) {
      const frame = i % 2 === 0 ? soft : withCard;
      const s = tracker.update(frame);
      expect(s[0].phase).not.toBe('ABSENT');
      expect(s[0].present).toBe(true);
    }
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
