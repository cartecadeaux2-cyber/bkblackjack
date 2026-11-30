import { describe, expect, it } from 'vitest';
import { CardDetector } from './cardDetector.js';
import { buildCalibrationFromImageZones } from './calibration.js';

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

describe('CardDetector zone score', () => {
  it('detects a bright card after empty baseline', () => {
    const W = 200;
    const H = 160;
    const zone = { x: 40, y: 30, w: 120, h: 100 };
    const cal = buildCalibrationFromImageZones({
      zones: {
        DEALER: zone,
        PLAYER_1: { x: 0, y: 0, w: 20, h: 20 },
        PLAYER_2: { x: 0, y: 20, w: 20, h: 20 },
        PLAYER_3: { x: 0, y: 40, w: 20, h: 20 },
      },
      imageSize: { width: W, height: H },
    });

    const empty = makeFrame(W, H, () => [20, 90, 35]);
    const det = new CardDetector();
    det.captureBaselines(empty, cal);

    const withCard = makeFrame(W, H, (x, y) => {
      if (x >= 60 && x < 130 && y >= 45 && y < 115) return [240, 240, 235];
      return [20, 90, 35];
    });

    const dets = det.detect(withCard, cal, ['DEALER']);
    expect(dets.length).toBeGreaterThanOrEqual(1);
    expect(dets[0].zone).toBe('DEALER');
    const scores = det.getLastScores();
    expect(scores.find((s) => s.zone === 'DEALER')?.present).toBe(true);
  });

  it('stays quiet on empty table matching baseline', () => {
    const W = 160;
    const H = 120;
    const zone = { x: 20, y: 20, w: 100, h: 80 };
    const cal = buildCalibrationFromImageZones({
      zones: {
        DEALER: zone,
        PLAYER_1: { x: 0, y: 0, w: 10, h: 10 },
        PLAYER_2: { x: 0, y: 10, w: 10, h: 10 },
        PLAYER_3: { x: 0, y: 20, w: 10, h: 10 },
      },
      imageSize: { width: W, height: H },
    });
    const empty = makeFrame(W, H, () => [25, 80, 40]);
    const det = new CardDetector();
    det.captureBaselines(empty, cal);
    const again = makeFrame(W, H, () => [26, 81, 41]);
    const dets = det.detect(again, cal, ['DEALER']);
    expect(dets.length).toBe(0);
    expect(det.getLastScores().find((s) => s.zone === 'DEALER')?.present).toBe(
      false,
    );
  });
});
