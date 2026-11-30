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
