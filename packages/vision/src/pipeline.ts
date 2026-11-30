import type { ZoneId } from '@bk/shared';
import {
  buildCalibration,
  buildCalibrationFromImageZones,
  suggestTableCorners,
} from './calibration.js';
import type { Rect } from './types.js';
import { CardDetector, zoneForRect } from './cardDetector.js';
import {
  buildProceduralTemplates,
  CardClassifier,
  warpQuadToRect,
} from './classifier.js';
import { MarkerDetector } from './markerDetector.js';
import { ObjectTracker } from './tracker.js';
import type {
  CalibrationData,
  FrameMetrics,
  Point2D,
  VisionEvent,
  VisionFrameResult,
} from './types.js';

export interface PipelineConfig {
  confirmVotes: number;
  confirmConfidence: number;
  targetProcessWidth: number;
  maxFrameBudgetMs: number;
}

const DEFAULT_CFG: PipelineConfig = {
  confirmVotes: 2,
  confirmConfidence: 0.72,
  targetProcessWidth: 480,
  maxFrameBudgetMs: 35,
};

/**
 * Full local CV pipeline for the camera phone.
 * Fast path: ROI-only detection, multi-orientation classify, light anti-flap.
 */
export class VisionPipeline {
  private calibration: CalibrationData | null = null;
  private detector = new CardDetector();
  private markers = new MarkerDetector();
  private cardTracker = new ObjectTracker({
    stableFramesRequired: 2,
    moveThresholdPx: 22,
    iouThreshold: 0.2,
    maxMissing: 10,
  });
  private markerTrackerRed = new ObjectTracker({
    stableFramesRequired: 2,
    moveThresholdPx: 25,
  });
  private markerTrackerBlue = new ObjectTracker({
    stableFramesRequired: 2,
    moveThresholdPx: 25,
  });
  private classifier = new CardClassifier();
  private cfg: PipelineConfig;
  private lastTs = 0;
  private fps = 0;
  private frameIndex = 0;
  private emittedCards = new Set<string>();

  constructor(cfg: Partial<PipelineConfig> = {}) {
    this.cfg = { ...DEFAULT_CFG, ...cfg };
    this.classifier.setTemplates(buildProceduralTemplates(24, 36));
  }

  getCalibration(): CalibrationData | null {
    return this.calibration;
  }

  setCalibration(cal: CalibrationData | null): void {
    this.calibration = cal;
  }

  calibrateFromCorners(
    corners: [Point2D, Point2D, Point2D, Point2D],
    imageSize: { width: number; height: number },
  ): CalibrationData | null {
    const cal = buildCalibration({ tableCorners: corners, imageSize });
    this.calibration = cal;
    return cal;
  }

  autoCalibrate(frame: ImageData): CalibrationData | null {
    const corners = suggestTableCorners(frame);
    return this.calibrateFromCorners(corners, {
      width: frame.width,
      height: frame.height,
    });
  }

  /** Lock zones from user taps (image-pixel rectangles). */
  calibrateFromImageZones(
    zones: Partial<Record<ZoneId, Rect>>,
    imageSize: { width: number; height: number },
  ): CalibrationData {
    const cal = buildCalibrationFromImageZones({ zones, imageSize });
    this.calibration = cal;
    this.resetTracking();
    return cal;
  }

  resetTracking(): void {
    this.cardTracker.reset();
    this.markerTrackerRed.reset();
    this.markerTrackerBlue.reset();
    this.emittedCards.clear();
  }

  processFrame(
    frame: ImageData,
    now = typeof performance !== 'undefined' ? performance.now() : Date.now(),
  ): VisionFrameResult {
    const t0 = now;
    const nowMs = () =>
      typeof performance !== 'undefined' ? performance.now() : Date.now();
    const events: VisionEvent[] = [];
    this.frameIndex += 1;

    // No detection until zones are locked
    if (!this.calibration) {
      const latencyMs = nowMs() - t0;
      return {
        cards: [],
        markers: [],
        metrics: {
          fps: this.fps,
          latencyMs,
          processedRois: 0,
          detections: 0,
          tracks: 0,
        },
        events: [],
      };
    }

    const cardDets = this.detector.detect(frame, this.calibration);
    if (this.calibration) {
      for (const d of cardDets) {
        d.zone = zoneForRect(d.bbox, this.calibration) ?? d.zone;
      }
    }

    const cards = this.cardTracker.update(cardDets, 'CARD');

    // Classify at most 3 tracks per frame (budget) — prefer new/candidate
    const toClassify = cards
      .filter(
        (t) =>
          t.status !== 'MOVING' &&
          t.zone &&
          !t.zone.startsWith('BET_') &&
          t.status !== 'CONFIRMED',
      )
      .slice(0, 3);

    // Still refresh confirmed occasionally every 8 frames
    if (this.frameIndex % 8 === 0) {
      for (const t of cards) {
        if (t.status === 'CONFIRMED' && toClassify.length < 3) toClassify.push(t);
      }
    }

    for (const track of toClassify) {
      if (!track.zone) continue;

      const warped = warpQuadToRect(
        frame,
        track.bbox.w >= track.bbox.h
          ? [
              { x: track.bbox.x, y: track.bbox.y },
              { x: track.bbox.x + track.bbox.w, y: track.bbox.y },
              { x: track.bbox.x + track.bbox.w, y: track.bbox.y + track.bbox.h },
              { x: track.bbox.x, y: track.bbox.y + track.bbox.h },
            ]
          : [
              { x: track.bbox.x, y: track.bbox.y },
              { x: track.bbox.x + track.bbox.w, y: track.bbox.y },
              { x: track.bbox.x + track.bbox.w, y: track.bbox.y + track.bbox.h },
              { x: track.bbox.x, y: track.bbox.y + track.bbox.h },
            ],
        96,
        140,
      );

      const cls = this.classifier.classify(warped);
      const status = this.cardTracker.setClassification(
        track.trackingId,
        cls.rank,
        cls.suit,
        cls.confidence,
        cls.isFaceDown,
        this.cfg.confirmVotes,
        this.cfg.confirmConfidence,
      );

      const emitKey = `${track.trackingId}:${status}:${cls.rank}:${cls.suit}`;
      if (
        (status === 'CONFIRMED' ||
          status === 'HIDDEN' ||
          status === 'NEEDS_CONFIRMATION') &&
        !this.emittedCards.has(emitKey)
      ) {
        if (status === 'CONFIRMED') {
          const idKey = `${track.trackingId}:CONFIRMED`;
          if (this.emittedCards.has(idKey)) continue;
          this.emittedCards.add(idKey);
        } else {
          this.emittedCards.add(emitKey);
        }

        events.push({
          type: 'CARD_UPDATE',
          trackingId: track.trackingId,
          zone: track.zone as ZoneId,
          rank: cls.rank ?? track.lastKnownCard?.rank,
          suit: cls.suit ?? track.lastKnownCard?.suit,
          confidence: cls.confidence,
          status,
        });
      }
    }

    // Markers every other frame (cheaper)
    let redTracks = this.markerTrackerRed.getTracks().filter((t) => t.kind === 'MARKER_RED');
    let blueTracks = this.markerTrackerBlue
      .getTracks()
      .filter((t) => t.kind === 'MARKER_BLUE');

    if (this.frameIndex % 2 === 0) {
      const { red, blue } = this.markers.detect(frame, this.calibration);
      redTracks = this.markerTrackerRed.update(red, 'MARKER_RED');
      blueTracks = this.markerTrackerBlue.update(blue, 'MARKER_BLUE');
    }

    for (const t of redTracks) {
      if (t.emittedAction) continue;
      if (t.stableFrames < 2) continue;
      if (!t.zone?.startsWith('PLAYER_')) continue;
      this.markerTrackerRed.markActionEmitted(t.trackingId);
      events.push({
        type: 'MARKER_ACTION',
        trackingId: t.trackingId,
        zone: t.zone,
        color: 'RED',
        action: 'STAND',
        confidence: 0.9,
      });
    }

    for (const t of blueTracks) {
      if (t.emittedAction) continue;
      if (t.stableFrames < 2) continue;
      if (!t.zone?.startsWith('PLAYER_')) continue;
      this.markerTrackerBlue.markActionEmitted(t.trackingId);
      events.push({
        type: 'MARKER_ACTION',
        trackingId: t.trackingId,
        zone: t.zone,
        color: 'BLUE',
        action: 'HIT',
        confidence: 0.9,
      });
    }

    const latencyMs = nowMs() - t0;
    if (this.lastTs) {
      const dt = now - this.lastTs;
      this.fps = dt > 0 ? 1000 / dt : this.fps;
    }
    this.lastTs = now;

    return {
      cards,
      markers: [...redTracks, ...blueTracks],
      metrics: {
        fps: Math.round(this.fps * 10) / 10,
        latencyMs: Math.round(latencyMs * 10) / 10,
        processedRois: this.calibration
          ? Object.keys(this.calibration.zones).filter((z) => !z.startsWith('BET_'))
              .length
          : 1,
        detections: cardDets.length,
        tracks: cards.length,
      } satisfies FrameMetrics,
      events,
    };
  }
}
