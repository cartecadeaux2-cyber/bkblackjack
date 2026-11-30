import type { Rank, Suit, ZoneId } from '@bk/shared';

export interface Point2D {
  x: number;
  y: number;
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface CalibrationData {
  /** 3x3 row-major homography: image → table plane */
  homography: number[];
  /** Inverse: table → image */
  inverseHomography: number[];
  /** Zone rects in the same space as homography destination (often = image px). */
  zones: Partial<Record<ZoneId, Rect>>;
  imageSize: { width: number; height: number };
  tableSize: { width: number; height: number };
  calibratedAt: number;
  /** True when zones were tapped manually in image space (identity H). */
  manualImageZones?: boolean;
}

export interface DetectionCandidate {
  id: string;
  bbox: Rect;
  centroid: Point2D;
  zone: ZoneId | null;
  area: number;
  aspectRatio: number;
  corners: Point2D[];
}

export type TrackStatus =
  | 'MOVING'
  | 'CANDIDATE'
  | 'CONFIRMED'
  | 'HIDDEN'
  | 'NEEDS_CONFIRMATION'
  | 'LOST';

export interface TrackedObject {
  trackingId: string;
  bbox: Rect;
  centroid: Point2D;
  zone: ZoneId | null;
  status: TrackStatus;
  age: number;
  stableFrames: number;
  missingFrames: number;
  velocity: Point2D;
  lastKnownCard: { rank: Rank; suit: Suit } | null;
  candidateCard: { rank: Rank; suit: Suit } | null;
  candidateVotes: Map<string, number>;
  confidence: number;
  kind: 'CARD' | 'MARKER_RED' | 'MARKER_BLUE';
  emittedAction: boolean;
}

export interface ClassificationResult {
  rank: Rank | null;
  suit: Suit | null;
  confidence: number;
  isFaceDown: boolean;
}

export interface FrameMetrics {
  fps: number;
  latencyMs: number;
  processedRois: number;
  detections: number;
  tracks: number;
}

export interface VisionFrameResult {
  cards: TrackedObject[];
  markers: TrackedObject[];
  metrics: FrameMetrics;
  events: VisionEvent[];
}

export type VisionEvent =
  | {
      type: 'CARD_UPDATE';
      trackingId: string;
      zone: ZoneId;
      rank?: Rank;
      suit?: Suit;
      confidence: number;
      status: TrackStatus;
    }
  | {
      type: 'MARKER_ACTION';
      trackingId: string;
      zone: ZoneId;
      color: 'RED' | 'BLUE';
      action: 'STAND' | 'HIT';
      confidence: number;
    }
  | {
      type: 'CARD_REMOVED';
      trackingId: string;
      zone: ZoneId;
    };
