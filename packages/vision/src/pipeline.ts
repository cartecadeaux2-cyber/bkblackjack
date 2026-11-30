import type { ZoneId } from '@bk/shared';
import { buildCalibration, suggestTableCorners } from './calibration.js';
import { CardDetector, zoneForPoint } from './cardDetector.js';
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
  confirmVotes: 3,
  confirmConfidence: 0.82,
  targetProcessWidth: 640,
  maxFrameBudgetMs: 40,
};

/**
 * Full local CV pipeline for the camera phone.
 * Emits structured events only — never streams video upstream.
 */
export class VisionPipeline {
  private calibration: CalibrationData | null = null;
  private detector = new CardDetector();
  private markers = new MarkerDetector();
  private cardTracker = new ObjectTracker();
  private markerTrackerRed = new ObjectTracker();
  private markerTrackerBlue = new ObjectTracker();
  private classifier = new CardClassifier();
  private cfg: PipelineConfig;
  private lastTs = 0;
  private fps = 0;
  private emittedCards = new Set<string>();

  constructor(cfg: Partial<PipelineConfig> = {}) {
    this.cfg = { ...DEFAULT_CFG, ...cfg };
    this.classifier.setTemplates(buildProceduralTemplates());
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

  resetTracking(): void {
    this.cardTracker.reset();
    this.markerTrackerRed.reset();
    this.markerTrackerBlue.reset();
    this.emittedCards.clear();
  }

  processFrame(frame: ImageData, now = (typeof performance !== 'undefined' ? performance.now() : Date.now())): VisionFrameResult {
    const t0 = now;
    const nowMs = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
    const events: VisionEvent[] = [];

    // Card detections in ROIs
    const cardDets = this.detector.detect(frame, this.calibration);
    // Re-associate zone via centroid if needed
    if (this.calibration) {
      for (const d of cardDets) {
        d.zone = zoneForPoint(d.centroid, this.calibration) ?? d.zone;
      }
    }

    const cards = this.cardTracker.update(cardDets, 'CARD');

    for (const track of cards) {
      if (track.status === 'MOVING') continue;
      if (!track.zone || track.zone.startsWith('BET_')) continue;

      const warped = warpQuadToRect(frame, [
        { x: track.bbox.x, y: track.bbox.y },
        { x: track.bbox.x + track.bbox.w, y: track.bbox.y },
        { x: track.bbox.x + track.bbox.w, y: track.bbox.y + track.bbox.h },
        { x: track.bbox.x, y: track.bbox.y + track.bbox.h },
      ], 120, 180);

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
        (status === 'CONFIRMED' || status === 'HIDDEN' || status === 'NEEDS_CONFIRMATION') &&
        !this.emittedCards.has(emitKey)
      ) {
        // Only emit CONFIRMED once per identity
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

    // Markers
    const { red, blue } = this.markers.detect(frame, this.calibration);
    const redTracks = this.markerTrackerRed.update(red, 'MARKER_RED');
    const blueTracks = this.markerTrackerBlue.update(blue, 'MARKER_BLUE');

    for (const t of redTracks) {
      if (t.emittedAction) continue;
      if (t.status !== 'CANDIDATE' && t.stableFrames < 4) continue;
      if (!t.zone?.startsWith('PLAYER_')) continue;
      t.status = 'CONFIRMED';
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
      if (t.status !== 'CANDIDATE' && t.stableFrames < 4) continue;
      if (!t.zone?.startsWith('PLAYER_')) continue;
      t.status = 'CONFIRMED';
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

    const metrics: FrameMetrics = {
      fps: Math.round(this.fps * 10) / 10,
      latencyMs: Math.round(latencyMs * 10) / 10,
      processedRois: this.calibration
        ? Object.keys(this.calibration.zones).filter((z) => !z.startsWith('BET_')).length
        : 1,
      detections: cardDets.length,
      tracks: cards.length,
    };

    return {
      cards,
      markers: [...redTracks, ...blueTracks],
      metrics,
      events,
    };
  }
}
