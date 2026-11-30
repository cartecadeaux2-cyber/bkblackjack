import type { ZoneId } from '@bk/shared';
import { centroid, distance, iou } from './geometry.js';
import type { DetectionCandidate, TrackedObject, TrackStatus } from './types.js';

let trackSeq = 0;
function nextId(): string {
  trackSeq += 1;
  return `card_${trackSeq}`;
}

export interface TrackerOptions {
  iouThreshold: number;
  maxMissing: number;
  moveThresholdPx: number;
  stableFramesRequired: number;
}

const DEFAULTS: TrackerOptions = {
  iouThreshold: 0.15,
  maxMissing: 15,
  moveThresholdPx: 40,
  stableFramesRequired: 1,
};

/**
 * Multi-object tracker with IoU association + temporal identity.
 * A card visible for 100 frames remains ONE object.
 */
export class ObjectTracker {
  private tracks = new Map<string, TrackedObject>();
  private opts: TrackerOptions;

  constructor(opts: Partial<TrackerOptions> = {}) {
    this.opts = { ...DEFAULTS, ...opts };
  }

  getTracks(): TrackedObject[] {
    return [...this.tracks.values()];
  }

  reset(): void {
    this.tracks.clear();
  }

  update(
    detections: DetectionCandidate[],
    kind: TrackedObject['kind'] = 'CARD',
  ): TrackedObject[] {
    const trackList = [...this.tracks.values()].filter((t) => t.kind === kind);
    const matchedTrack = new Set<string>();
    const matchedDet = new Set<number>();

    // Greedy IoU matching
    const pairs: Array<{ ti: number; di: number; score: number }> = [];
    for (let ti = 0; ti < trackList.length; ti++) {
      for (let di = 0; di < detections.length; di++) {
        const score = iou(trackList[ti].bbox, detections[di].bbox);
        if (score >= this.opts.iouThreshold) {
          pairs.push({ ti, di, score });
        }
      }
    }
    pairs.sort((a, b) => b.score - a.score);
    for (const p of pairs) {
      const track = trackList[p.ti];
      if (matchedTrack.has(track.trackingId) || matchedDet.has(p.di)) continue;
      matchedTrack.add(track.trackingId);
      matchedDet.add(p.di);
      this.applyDetection(track, detections[p.di]);
    }

    // Unmatched detections → new tracks (start as CANDIDATE for fast recognition)
    for (let di = 0; di < detections.length; di++) {
      if (matchedDet.has(di)) continue;
      const d = detections[di];
      const id = nextId();
      const track: TrackedObject = {
        trackingId: id,
        bbox: d.bbox,
        centroid: d.centroid,
        zone: d.zone,
        status: 'CANDIDATE',
        age: 1,
        stableFrames: 1,
        missingFrames: 0,
        velocity: { x: 0, y: 0 },
        lastKnownCard: null,
        candidateCard: null,
        candidateVotes: new Map(),
        confidence: 0,
        kind,
        emittedAction: false,
      };
      this.tracks.set(id, track);
    }

    // Unmatched tracks → missing
    for (const track of trackList) {
      if (matchedTrack.has(track.trackingId)) continue;
      track.missingFrames += 1;
      track.age += 1;
      if (track.missingFrames > this.opts.maxMissing) {
        track.status = 'LOST';
        this.tracks.delete(track.trackingId);
      }
    }

    return [...this.tracks.values()].filter((t) => t.kind === kind);
  }

  private applyDetection(track: TrackedObject, d: DetectionCandidate): void {
    const prev = track.centroid;
    const next = d.centroid;
    track.velocity = { x: next.x - prev.x, y: next.y - prev.y };
    const moved = distance(prev, next);
    track.bbox = d.bbox;
    track.centroid = next;
    track.zone = d.zone ?? track.zone;
    track.missingFrames = 0;
    track.age += 1;

    if (moved > this.opts.moveThresholdPx) {
      track.status = 'MOVING';
      track.stableFrames = 0;
    } else {
      track.stableFrames += 1;
      if (track.stableFrames >= this.opts.stableFramesRequired) {
        if (track.status === 'MOVING' || track.status === 'LOST') {
          track.status = 'CANDIDATE';
        }
      }
    }
  }

  setClassification(
    trackingId: string,
    rank: string | null,
    suit: string | null,
    confidence: number,
    isFaceDown: boolean,
    confirmVotes = 3,
    confirmConfidence = 0.82,
  ): TrackStatus {
    const track = this.tracks.get(trackingId);
    if (!track) return 'LOST';

    if (isFaceDown) {
      track.status = 'HIDDEN';
      track.confidence = confidence;
      track.candidateCard = null;
      return track.status;
    }

    if (!rank || !suit) {
      if (confidence < 0.5 && track.lastKnownCard) {
        // Keep last known — do not flap
        return track.status;
      }
      track.status = 'NEEDS_CONFIRMATION';
      track.confidence = confidence;
      return track.status;
    }

    const key = `${rank}_${suit}`;
    const votes = (track.candidateVotes.get(key) ?? 0) + 1;
    track.candidateVotes.set(key, votes);
    track.candidateCard = { rank: rank as TrackedObject['candidateCard'] extends null ? never : NonNullable<TrackedObject['candidateCard']>['rank'], suit: suit as never };
    // Fix typing properly:
    track.candidateCard = { rank: rank as import('@bk/shared').Rank, suit: suit as import('@bk/shared').Suit };
    track.confidence = confidence;

    if (track.status === 'MOVING') {
      return track.status;
    }

    if (confidence < confirmConfidence) {
      track.status = 'CANDIDATE';
      return track.status;
    }

    if (votes >= confirmVotes) {
      // Anti-flapping: only update lastKnown if consistent
      if (
        track.lastKnownCard &&
        (track.lastKnownCard.rank !== rank || track.lastKnownCard.suit !== suit)
      ) {
        // Require extra votes to flip identity
        if (votes < confirmVotes + 2) {
          track.status = 'CANDIDATE';
          return track.status;
        }
      }
      track.lastKnownCard = {
        rank: rank as import('@bk/shared').Rank,
        suit: suit as import('@bk/shared').Suit,
      };
      track.status = 'CONFIRMED';
      track.candidateVotes.clear();
      track.candidateVotes.set(key, votes);
    } else {
      track.status = 'CANDIDATE';
    }

    return track.status;
  }

  associateZone(trackingId: string, zone: ZoneId | null): void {
    const t = this.tracks.get(trackingId);
    if (t) t.zone = zone;
  }

  markActionEmitted(trackingId: string): void {
    const t = this.tracks.get(trackingId);
    if (t) t.emittedAction = true;
  }
}
