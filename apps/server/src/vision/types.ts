import type { Rank, Suit, ZoneId } from '@bk/shared';

export type VisionZoneKey = 'DEALER' | 'PLAYER_1' | 'PLAYER_2' | 'PLAYER_3';

export type VisionCardCode =
  | `${Rank}${'S' | 'H' | 'D' | 'C'}`
  | string;

export interface VisionCard {
  rank: Rank;
  suit: Suit;
  /** Compact code e.g. AH, 10S */
  code: string;
  confidence: number;
}

export type VisionZoneStatus = 'empty' | 'cards' | 'unclear';

export interface VisionZoneResult {
  zone: VisionZoneKey;
  status: VisionZoneStatus;
  cards: VisionCard[];
  confidence: number;
  raw?: unknown;
  provider: string;
  model: string;
  latencyMs: number;
}

export interface VisionAnalyzeRequest {
  sessionId: string;
  zone: VisionZoneKey;
  /** JPEG/PNG base64 (no data: prefix required but accepted) */
  imageBase64: string;
  mimeType?: string;
}

export type CardTrackEvent =
  | {
      type: 'CARD_ADDED';
      zone: VisionZoneKey;
      card: VisionCard;
    }
  | {
      type: 'CARD_REMOVED';
      zone: VisionZoneKey;
      card: VisionCard;
    };

export interface ZoneHandState {
  zone: VisionZoneKey;
  status: VisionZoneStatus;
  cards: VisionCard[];
  confidence: number;
  updatedAt: number;
  lastProvider?: string;
}

export interface SessionVisionState {
  sessionId: string;
  zones: Record<VisionZoneKey, ZoneHandState>;
  apiCalls: number;
  lastAnalysis: string;
  provider: string;
  model: string;
  ready: boolean;
}

export interface VisionProvider {
  readonly name: string;
  readonly model: string;
  isReady(): boolean;
  analyzeZoneCrop(
    imageBase64: string,
    mimeType: string,
    zone: VisionZoneKey,
  ): Promise<Omit<VisionZoneResult, 'zone' | 'latencyMs'>>;
}

export function zoneIdToVisionKey(z: ZoneId): VisionZoneKey | null {
  if (z === 'DEALER' || z === 'PLAYER_1' || z === 'PLAYER_2' || z === 'PLAYER_3') {
    return z;
  }
  return null;
}

export function suitToLetter(s: Suit): 'S' | 'H' | 'D' | 'C' {
  if (s === 'SPADES') return 'S';
  if (s === 'HEARTS') return 'H';
  if (s === 'DIAMONDS') return 'D';
  return 'C';
}

export function letterToSuit(l: string): Suit | null {
  const u = l.toUpperCase().trim();
  if (u === 'S' || u === 'SPADES' || u === 'SPADE' || u === 'PIQUE') return 'SPADES';
  if (u === 'H' || u === 'HEARTS' || u === 'HEART' || u === 'COEUR' || u === 'CŒUR')
    return 'HEARTS';
  if (u === 'D' || u === 'DIAMONDS' || u === 'DIAMOND' || u === 'CARREAU')
    return 'DIAMONDS';
  if (u === 'C' || u === 'CLUBS' || u === 'CLUB' || u === 'TREFLE' || u === 'TRÈFLE')
    return 'CLUBS';
  return null;
}

export function cardCode(rank: Rank, suit: Suit): string {
  return `${rank}${suitToLetter(suit)}`;
}
