export type Rank =
  | 'A'
  | '2'
  | '3'
  | '4'
  | '5'
  | '6'
  | '7'
  | '8'
  | '9'
  | '10'
  | 'J'
  | 'Q'
  | 'K';

export type Suit = 'HEARTS' | 'DIAMONDS' | 'CLUBS' | 'SPADES';

export type ZoneId =
  | 'PLAYER_1'
  | 'PLAYER_2'
  | 'PLAYER_3'
  | 'DEALER'
  | 'BET_1'
  | 'BET_2'
  | 'BET_3';

export interface PlayingCard {
  rank: Rank;
  suit: Suit;
}

export interface HiddenCard {
  hidden: true;
}

export type CardValue = PlayingCard | HiddenCard;

export function isHidden(card: CardValue): card is HiddenCard {
  return 'hidden' in card && card.hidden === true;
}

export function isPlayingCard(card: CardValue): card is PlayingCard {
  return !isHidden(card);
}

export function cardKey(card: PlayingCard): string {
  return `${card.rank}_${card.suit}`;
}

export function formatCard(card: CardValue): string {
  if (isHidden(card)) return '??';
  const suitSymbol: Record<Suit, string> = {
    HEARTS: '♥',
    DIAMONDS: '♦',
    CLUBS: '♣',
    SPADES: '♠',
  };
  return `${card.rank}${suitSymbol[card.suit]}`;
}

export function rankValue(rank: Rank): number {
  if (rank === 'A') return 11;
  if (rank === 'K' || rank === 'Q' || rank === 'J' || rank === '10') return 10;
  return Number(rank);
}

export function sameRank(a: PlayingCard, b: PlayingCard): boolean {
  return a.rank === b.rank;
}

export const ALL_RANKS: Rank[] = [
  'A',
  '2',
  '3',
  '4',
  '5',
  '6',
  '7',
  '8',
  '9',
  '10',
  'J',
  'Q',
  'K',
];

export const ALL_SUITS: Suit[] = ['HEARTS', 'DIAMONDS', 'CLUBS', 'SPADES'];
