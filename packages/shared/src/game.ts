import type { CardValue, PlayingCard, ZoneId } from './cards.js';
import type { TableRules } from './rules.js';

export type GamePhase =
  | 'WAITING'
  | 'BETTING'
  | 'INITIAL_DEAL'
  | 'PLAYER_TURN'
  | 'DEALER_TURN'
  | 'RESULT'
  | 'NEW_ROUND';

export type HandStatus =
  | 'EMPTY'
  | 'DEALING'
  | 'ACTIVE'
  | 'WAITING_CARD'
  | 'STANDING'
  | 'BUST'
  | 'BLACKJACK'
  | 'DOUBLED'
  | 'FINISHED';

export type RoundResult =
  | 'WIN'
  | 'LOSS'
  | 'PUSH'
  | 'BLACKJACK'
  | 'BUST'
  | 'DEALER_BUST';

export type PlayerAction = 'HIT' | 'STAND' | 'DOUBLE' | 'SPLIT' | 'SURRENDER';

export interface HandTotal {
  hard: number;
  soft: number | null;
  /** Best playable total (<=21) or lowest bust total. */
  best: number;
  isSoft: boolean;
  isBlackjack: boolean;
  isBust: boolean;
}

export interface HandState {
  id: string;
  playerId: string;
  cards: CardValue[];
  status: HandStatus;
  bet: number;
  fromSplit: boolean;
  fromSplitAces: boolean;
  doubled: boolean;
  result?: RoundResult;
  total: HandTotal;
}

export interface PlayerState {
  id: string;
  seat: 1 | 2 | 3;
  name: string;
  zone: ZoneId;
  hands: HandState[];
  /** Index of currently active hand during split play. */
  activeHandIndex: number;
}

export interface DealerState {
  cards: CardValue[];
  status: HandStatus;
  total: HandTotal;
  holeRevealed: boolean;
}

export interface SessionConfig {
  sessionId: string;
  playerCount: 1 | 2 | 3;
  players: Array<{ seat: 1 | 2 | 3; name: string }>;
  rules: TableRules;
}

export interface GameState {
  sessionId: string;
  phase: GamePhase;
  config: SessionConfig;
  players: PlayerState[];
  dealer: DealerState;
  /** Seat currently acting (1-3) or null. */
  activeSeat: number | null;
  activeHandId: string | null;
  dealOrderIndex: number;
  roundNumber: number;
  eventLog: GameLogEntry[];
  allowedActions: PlayerAction[];
  message: string;
  updatedAt: number;
}

export interface GameLogEntry {
  id: string;
  timestamp: number;
  message: string;
  type: string;
}

export interface TrackedCardObservation {
  id: string;
  zone: ZoneId;
  rank?: PlayingCard['rank'];
  suit?: PlayingCard['suit'];
  confidence: number;
  status:
    | 'MOVING'
    | 'CANDIDATE'
    | 'CONFIRMED'
    | 'HIDDEN'
    | 'NEEDS_CONFIRMATION';
  trackingId: string;
}
