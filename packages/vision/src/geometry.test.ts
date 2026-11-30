import { describe, expect, it } from 'vitest';
import {
  computeHomography,
  invertHomography3x3,
  iou,
  transformPoint,
} from './geometry.js';
import { ObjectTracker } from './tracker.js';
import { buildCalibration } from './calibration.js';

describe('homography', () => {
  it('maps unit square corners', () => {
    const src = [
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 50 },
      { x: 0, y: 50 },
    ];
    const dst = [
      { x: 0, y: 0 },
      { x: 1000, y: 0 },
      { x: 1000, y: 700 },
      { x: 0, y: 700 },
    ];
    const H = computeHomography(src, dst);
    expect(H).not.toBeNull();
    const p = transformPoint(H!, { x: 50, y: 25 });
    expect(p.x).toBeGreaterThan(400);
    expect(p.x).toBeLessThan(600);
    expect(p.y).toBeGreaterThan(300);
    expect(p.y).toBeLessThan(400);

    const inv = invertHomography3x3(H!);
    expect(inv).not.toBeNull();
    const back = transformPoint(inv!, p);
    expect(back.x).toBeCloseTo(50, 0);
    expect(back.y).toBeCloseTo(25, 0);
  });
});

describe('iou + tracker persistence', () => {
  it('keeps one track across many frames', () => {
    const tracker = new ObjectTracker({ stableFramesRequired: 3, moveThresholdPx: 5 });
    let id: string | null = null;
    for (let i = 0; i < 100; i++) {
      const tracks = tracker.update(
        [
          {
            id: 'd',
            bbox: { x: 10 + i * 0.05, y: 10, w: 40, h: 60 },
            centroid: { x: 30 + i * 0.05, y: 40 },
            zone: 'PLAYER_1',
            area: 2400,
            aspectRatio: 1.5,
            corners: [],
          },
        ],
        'CARD',
      );
      expect(tracks).toHaveLength(1);
      if (!id) id = tracks[0].trackingId;
      expect(tracks[0].trackingId).toBe(id);
    }
  });

  it('anti-flap requires votes before confirm', () => {
    const tracker = new ObjectTracker({ stableFramesRequired: 1, moveThresholdPx: 100 });
    tracker.update(
      [
        {
          id: 'd',
          bbox: { x: 0, y: 0, w: 40, h: 60 },
          centroid: { x: 20, y: 30 },
          zone: 'PLAYER_1',
          area: 2400,
          aspectRatio: 1.5,
          corners: [],
        },
      ],
      'CARD',
    );
    const id = tracker.getTracks()[0].trackingId;
    // stabilize
    tracker.update(
      [
        {
          id: 'd',
          bbox: { x: 0, y: 0, w: 40, h: 60 },
          centroid: { x: 20, y: 30 },
          zone: 'PLAYER_1',
          area: 2400,
          aspectRatio: 1.5,
          corners: [],
        },
      ],
      'CARD',
    );

    expect(tracker.setClassification(id, '8', 'SPADES', 0.9, false, 3, 0.8)).not.toBe(
      'CONFIRMED',
    );
    tracker.setClassification(id, '8', 'SPADES', 0.92, false, 3, 0.8);
    expect(tracker.setClassification(id, '8', 'SPADES', 0.94, false, 3, 0.8)).toBe(
      'CONFIRMED',
    );
  });
});

describe('calibration', () => {
  it('builds zones for P1-P3 + dealer', () => {
    const cal = buildCalibration({
      tableCorners: [
        { x: 0, y: 0 },
        { x: 640, y: 0 },
        { x: 640, y: 480 },
        { x: 0, y: 480 },
      ],
      imageSize: { width: 640, height: 480 },
    });
    expect(cal).not.toBeNull();
    expect(cal!.zones.PLAYER_1).toBeDefined();
    expect(cal!.zones.PLAYER_2).toBeDefined();
    expect(cal!.zones.PLAYER_3).toBeDefined();
    expect(cal!.zones.DEALER).toBeDefined();
  });
});

import { buildCalibrationFromImageZones, normalizeRect } from './calibration.js';

describe('manual image zones', () => {
  it('normalizeRect order-independent', () => {
    const r = normalizeRect({ x: 100, y: 200 }, { x: 40, y: 50 });
    expect(r).toEqual({ x: 40, y: 50, w: 60, h: 150 });
  });

  it('locks tapped ROIs in image space', () => {
    const cal = buildCalibrationFromImageZones({
      imageSize: { width: 480, height: 640 },
      zones: {
        DEALER: { x: 40, y: 20, w: 400, h: 120 },
        PLAYER_1: { x: 20, y: 200, w: 140, h: 160 },
      },
    });
    expect(cal.manualImageZones).toBe(true);
    expect(cal.zones.DEALER).toEqual({ x: 40, y: 20, w: 400, h: 120 });
  });
});


describe('iou', () => {
  it('computes overlap', () => {
    expect(iou({ x: 0, y: 0, w: 10, h: 10 }, { x: 0, y: 0, w: 10, h: 10 })).toBe(1);
    expect(iou({ x: 0, y: 0, w: 10, h: 10 }, { x: 20, y: 20, w: 10, h: 10 })).toBe(0);
  });
});
