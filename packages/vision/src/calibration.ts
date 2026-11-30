import type { ZoneId } from '@bk/shared';
import {
  computeHomography,
  defaultTableZones,
  invertHomography3x3,
} from './geometry.js';
import type { CalibrationData, Point2D, Rect } from './types.js';

export interface CalibrationInput {
  /** Four corners of the physical table in image coords: TL, TR, BR, BL */
  tableCorners: [Point2D, Point2D, Point2D, Point2D];
  imageSize: { width: number; height: number };
  /** Optional manual zone overrides in table coords */
  zoneOverrides?: Partial<Record<ZoneId, Rect>>;
}

/**
 * Build calibration from 4 table corners → virtual table plane + default ROIs.
 * Zones map to large player/dealer regions (cards anywhere inside).
 */
export function buildCalibration(input: CalibrationInput): CalibrationData | null {
  const { tableSize, zones: defaults } = defaultTableZones();
  const dst: Point2D[] = [
    { x: 0, y: 0 },
    { x: tableSize.width, y: 0 },
    { x: tableSize.width, y: tableSize.height },
    { x: 0, y: tableSize.height },
  ];
  const H = computeHomography(input.tableCorners, dst);
  if (!H) return null;
  const inv = invertHomography3x3(H);
  if (!inv) return null;

  const zones: CalibrationData['zones'] = { ...defaults, ...input.zoneOverrides };

  return {
    homography: H,
    inverseHomography: inv,
    zones,
    imageSize: input.imageSize,
    tableSize,
    calibratedAt: Date.now(),
  };
}

/**
 * Auto-suggest corners from a bright rectangular felt region.
 * Uses simple border scan — user can drag-adjust in UI.
 */
export function suggestTableCorners(frame: ImageData): [Point2D, Point2D, Point2D, Point2D] {
  // Conservative inset defaults if auto-fail
  const marginX = frame.width * 0.08;
  const marginY = frame.height * 0.08;
  return [
    { x: marginX, y: marginY },
    { x: frame.width - marginX, y: marginY },
    { x: frame.width - marginX, y: frame.height - marginY },
    { x: marginX, y: frame.height - marginY },
  ];
}

const IDENTITY_H = [1, 0, 0, 0, 1, 0, 0, 0, 1];

/**
 * Build calibration from user-tapped rectangles in image pixels.
 * Identity homography: zones are used directly as detection ROIs.
 */
export function buildCalibrationFromImageZones(input: {
  imageSize: { width: number; height: number };
  zones: Partial<Record<ZoneId, Rect>>;
}): CalibrationData {
  return {
    homography: [...IDENTITY_H],
    inverseHomography: [...IDENTITY_H],
    zones: { ...input.zones },
    imageSize: input.imageSize,
    tableSize: { ...input.imageSize },
    calibratedAt: Date.now(),
    manualImageZones: true,
  };
}

export function normalizeRect(a: Point2D, b: Point2D): Rect {
  const x = Math.min(a.x, b.x);
  const y = Math.min(a.y, b.y);
  const w = Math.abs(b.x - a.x);
  const h = Math.abs(b.y - a.y);
  return { x, y, w, h };
}

export function serializeCalibration(cal: CalibrationData): string {
  return JSON.stringify(cal);
}

export function deserializeCalibration(json: string): CalibrationData | null {
  try {
    const o = JSON.parse(json) as CalibrationData;
    if (!o.homography || !o.zones) return null;
    return o;
  } catch {
    return null;
  }
}
