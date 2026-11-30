import type { Rank, Suit, ZoneId } from '@bk/shared';
import {
  buildCalibration,
  buildCalibrationFromImageZones,
  suggestTableCorners,
} from './calibration.js';
import { iou } from './geometry.js';
import type { DetectionCandidate, Rect } from './types.js';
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

function iouRect(a: Rect, b: Rect): number {
  return iou(a, b);
}

export interface PipelineConfig {
  confirmVotes: number;
  confirmConfidence: number;
  targetProcessWidth: number;
  maxFrameBudgetMs: number;
}

const DEFAULT_CFG: PipelineConfig = {
  confirmVotes: 1,
  confirmConfidence: 0.55,
  targetProcessWidth: 480,
  maxFrameBudgetMs: 45,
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
    stableFramesRequired: 1,
    moveThresholdPx: 40,
    iouThreshold: 0.15,
    maxMissing: 15,
  });
  private markerTrackerRed = new ObjectTracker({
    stableFramesRequired: 2,
    moveThresholdPx: 35,
  });
  private markerTrackerBlue = new ObjectTracker({
    stableFramesRequired: 2,
    moveThresholdPx: 35,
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
    if (!cal) this.detector.clearBaselines();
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
    emptyFrame?: ImageData | null,
  ): CalibrationData {
    const cal = buildCalibrationFromImageZones({ zones, imageSize });
    this.calibration = cal;
    this.resetTracking();
    this.detector.clearBaselines();
    if (emptyFrame) {
      this.detector.captureBaselines(emptyFrame, cal);
    }
    return cal;
  }

  /** Re-capture empty baselines (zones must stay empty). */
  captureEmptyBaselines(frame: ImageData): boolean {
    if (!this.calibration) return false;
    this.detector.captureBaselines(frame, this.calibration);
    return this.detector.hasBaselines();
  }

  hasBaselines(): boolean {
    return this.detector.hasBaselines();
  }

  getZoneScores() {
    return this.detector.getLastScores();
  }

  resetTracking(): void {
    this.cardTracker.reset();
    this.markerTrackerRed.reset();
    this.markerTrackerBlue.reset();
    this.emittedCards.clear();
  }

  processFrame(
    frame: ImageData,
    nowOrExtra?:
      | number
      | {
          now?: number;
          extraDetections?: DetectionCandidate[];
          /** YOLO (or other) rank/suit hints keyed by rough bbox id */
          labels?: Array<{
            bbox: Rect;
            rank: string;
            suit: string;
            confidence: number;
          }>;
        },
  ): VisionFrameResult {
    const opts =
      typeof nowOrExtra === 'number' || nowOrExtra === undefined
        ? { now: nowOrExtra }
        : nowOrExtra;
    const now =
      opts.now ??
      (typeof performance !== 'undefined' ? performance.now() : Date.now());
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
    if (opts.extraDetections?.length) {
      cardDets.push(...opts.extraDetections);
    }
    if (this.calibration) {
      for (const d of cardDets) {
        // Keep YOLO-assigned zone; otherwise map bbox → zone
        d.zone = d.zone ?? zoneForRect(d.bbox, this.calibration);
      }
    }

    const cards = this.cardTracker.update(cardDets, 'CARD');

    // Classify up to 4 tracks/frame — include MOVING so jitter doesn't block recognition
    const toClassify = cards
      .filter((t) => t.zone && !t.zone.startsWith('BET_'))
      .sort((a, b) => {
        const score = (t: (typeof cards)[0]) =>
          t.status === 'CANDIDATE' ? 0 : t.status === 'MOVING' ? 1 : 2;
        return score(a) - score(b);
      })
      .slice(0, 4);

    for (const track of toClassify) {
      if (!track.zone) continue;

      // Prefer external ML label if IoU matches
      const yoloHit = opts.labels?.find((l) => iouRect(l.bbox, track.bbox) > 0.2);

      let cls = {
        rank: null as string | null,
        suit: null as string | null,
        confidence: 0,
        isFaceDown: false,
      };

      if (yoloHit) {
        cls = {
          rank: yoloHit.rank,
          suit: yoloHit.suit,
          confidence: Math.max(0.7, yoloHit.confidence),
          isFaceDown: false,
        };
      } else {
        const warped = warpQuadToRect(
          frame,
          [
            { x: track.bbox.x, y: track.bbox.y },
            { x: track.bbox.x + track.bbox.w, y: track.bbox.y },
            { x: track.bbox.x + track.bbox.w, y: track.bbox.y + track.bbox.h },
            { x: track.bbox.x, y: track.bbox.y + track.bbox.h },
          ],
          100,
          150,
        );
        cls = this.classifier.classify(warped);
      }

      let status = this.cardTracker.setClassification(
        track.trackingId,
        cls.rank,
        cls.suit,
        cls.confidence,
        cls.isFaceDown,
        this.cfg.confirmVotes,
        this.cfg.confirmConfidence,
      );

      // Presence fallback: blob in zone → announce even if rank is unsure.
      if (
        status !== 'HIDDEN' &&
        status !== 'CONFIRMED' &&
        track.age >= 1 &&
        (!cls.rank || !cls.suit || cls.confidence < this.cfg.confirmConfidence)
      ) {
        status = 'NEEDS_CONFIRMATION';
      }

      const emitKey = `${track.trackingId}:${status}:${cls.rank ?? 'u'}:${cls.suit ?? 'u'}`;
      if (
        (status === 'CONFIRMED' ||
          status === 'HIDDEN' ||
          status === 'NEEDS_CONFIRMATION') &&
        !this.emittedCards.has(emitKey)
      ) {
        if (status === 'CONFIRMED' || status === 'NEEDS_CONFIRMATION') {
          const idKey = `${track.trackingId}:EMITTED`;
          if (this.emittedCards.has(idKey) && status === 'NEEDS_CONFIRMATION') {
            // already announced presence — skip spam
            if (!cls.rank) continue;
          }
          this.emittedCards.add(idKey);
        }
        this.emittedCards.add(emitKey);

        events.push({
          type: 'CARD_UPDATE',
          trackingId: track.trackingId,
          zone: track.zone as ZoneId,
          rank: (cls.rank ?? track.lastKnownCard?.rank) as Rank | undefined,
          suit: (cls.suit ?? track.lastKnownCard?.suit) as Suit | undefined,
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
