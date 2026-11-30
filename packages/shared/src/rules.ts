export type DoubleRule = 'any_two_cards' | '9_to_11' | '10_to_11' | '11_only';
export type Soft17Rule = 'HIT' | 'STAND';
export type BlackjackPayout = '3:2' | '6:5';
export type HoleCardMode = 'hole_card' | 'no_hole_card';

export interface TableRules {
  deckCount: number;
  blackjackPayout: BlackjackPayout;
  dealerSoft17Rule: Soft17Rule;
  doubleRule: DoubleRule;
  doubleAfterSplit: boolean;
  splitAllowed: boolean;
  maxSplits: number;
  resplitAllowed: boolean;
  splitAces: boolean;
  /** How many cards dealt after splitting aces (usually 1 then stand). */
  cardsAfterSplitAces: number;
  surrenderAllowed: boolean;
  holeCardMode: HoleCardMode;
}

export const DEFAULT_RULES: TableRules = {
  deckCount: 6,
  blackjackPayout: '3:2',
  dealerSoft17Rule: 'STAND',
  doubleRule: 'any_two_cards',
  doubleAfterSplit: true,
  splitAllowed: true,
  maxSplits: 3,
  resplitAllowed: true,
  splitAces: true,
  cardsAfterSplitAces: 1,
  surrenderAllowed: false,
  holeCardMode: 'hole_card',
};
