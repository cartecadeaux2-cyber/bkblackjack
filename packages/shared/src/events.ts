import type { PlayingCard, Rank, Suit, ZoneId } from './cards.js';
import type { GameState, PlayerAction, SessionConfig } from './game.js';
import type { TableRules } from './rules.js';

export type ClientRole = 'DEALER' | 'CAMERA';

export interface BaseEvent {
  eventId: string;
  timestamp: number;
  sessionId: string;
}

export interface CardDetectedPayload {
  zone: ZoneId;
  rank?: Rank;
  suit?: Suit;
  confidence: number;
  trackingId: string;
  status: 'MOVING' | 'CANDIDATE' | 'CONFIRMED' | 'HIDDEN' | 'NEEDS_CONFIRMATION';
  boundingBox?: { x: number; y: number; w: number; h: number };
}

export interface MarkerDetectedPayload {
  zone: ZoneId;
  color: 'RED' | 'BLUE';
  action: 'STAND' | 'HIT';
  confidence: number;
  trackingId: string;
}

export interface CalibrationPayload {
  homography: number[];
  zones: Partial<Record<ZoneId, { x: number; y: number; w: number; h: number }>>;
  imageSize: { width: number; height: number };
}

export type ServerInboundEvent =
  | (BaseEvent & { type: 'CAMERA_HELLO'; cameraDeviceId: string })
  | (BaseEvent & { type: 'CARD_UPDATE'; payload: CardDetectedPayload })
  | (BaseEvent & { type: 'MARKER_ACTION'; payload: MarkerDetectedPayload })
  | (BaseEvent & { type: 'CALIBRATION_UPDATED'; payload: CalibrationPayload })
  | (BaseEvent & { type: 'CAMERA_METRICS'; fps: number; latencyMs: number })
  | (BaseEvent & {
      type: 'DEALER_COMMAND';
      command:
        | 'CREATE_SESSION'
        | 'START_ROUND'
        | 'CONFIRM_CARD'
        | 'CORRECT_CARD'
        | 'REVEAL_HOLE'
        | 'PLAYER_ACTION'
        | 'NEXT_ROUND'
        | 'UPDATE_RULES'
        | 'SET_BET'
        | 'MANUAL_ADD_CARD'
        | 'MANUAL_REMOVE_CARD'
        | 'SIMULATE';
      payload?: unknown;
    });

export type ServerOutboundEvent =
  | (BaseEvent & { type: 'SESSION_CREATED'; config: SessionConfig; joinUrl: string })
  | (BaseEvent & { type: 'GAME_STATE'; state: GameState })
  | (BaseEvent & { type: 'CAMERA_STATUS'; connected: boolean; fps?: number; latencyMs?: number })
  | (BaseEvent & { type: 'ERROR'; message: string; code?: string })
  | (BaseEvent & { type: 'EVENT_IGNORED'; reason: string; originalType: string })
  | (BaseEvent & { type: 'CARD_NEEDS_CONFIRMATION'; payload: CardDetectedPayload });

export interface CreateSessionRequest {
  playerCount: 1 | 2 | 3;
  players: Array<{ seat: 1 | 2 | 3; name: string }>;
  rules?: Partial<TableRules>;
}

export interface ManualCardCorrection {
  handId: string;
  cardIndex: number;
  card: PlayingCard | { hidden: true };
}

export interface PlayerActionRequest {
  action: PlayerAction;
  seat?: number;
  handId?: string;
}

export function createEventId(): string {
  return `evt_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 9)}`;
}
