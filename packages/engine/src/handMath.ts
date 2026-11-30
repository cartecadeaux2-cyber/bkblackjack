import {
  type CardValue,
  type HandTotal,
  type PlayingCard,
  isHidden,
  isPlayingCard,
  rankValue,
} from '@bk/shared';

export function computeHandTotal(cards: CardValue[]): HandTotal {
  const visible = cards.filter(isPlayingCard);
  if (visible.length === 0) {
    return {
      hard: 0,
      soft: null,
      best: 0,
      isSoft: false,
      isBlackjack: false,
      isBust: false,
    };
  }

  let hard = 0;
  let aces = 0;
  for (const card of visible) {
    if (card.rank === 'A') {
      aces += 1;
      hard += 1;
    } else {
      hard += rankValue(card.rank);
    }
  }

  let soft: number | null = null;
  let best = hard;
  let isSoft = false;

  if (aces > 0 && hard + 10 <= 21) {
    soft = hard + 10;
    best = soft;
    isSoft = true;
  }

  const hasHidden = cards.some(isHidden);
  const isBlackjack =
    !hasHidden &&
    visible.length === 2 &&
    best === 21 &&
    visible.some((c) => c.rank === 'A') &&
    visible.some((c) => rankValue(c.rank) === 10);

  return {
    hard,
    soft,
    best,
    isSoft,
    isBlackjack,
    isBust: best > 21,
  };
}

export function isPair(cards: CardValue[]): boolean {
  const visible = cards.filter(isPlayingCard);
  if (visible.length !== 2) return false;
  return visible[0].rank === visible[1].rank;
}

export function canDouble(
  cards: CardValue[],
  doubleRule: import('@bk/shared').DoubleRule,
  fromSplit: boolean,
  doubleAfterSplit: boolean,
): boolean {
  if (fromSplit && !doubleAfterSplit) return false;
  const visible = cards.filter(isPlayingCard);
  if (visible.length !== 2) return false;
  if (cards.some(isHidden)) return false;

  const total = computeHandTotal(cards).best;
  switch (doubleRule) {
    case 'any_two_cards':
      return true;
    case '9_to_11':
      return total >= 9 && total <= 11;
    case '10_to_11':
      return total >= 10 && total <= 11;
    case '11_only':
      return total === 11;
    default:
      return false;
  }
}

export function dealerShouldHit(
  total: HandTotal,
  soft17Rule: 'HIT' | 'STAND',
): boolean {
  if (total.isBust) return false;
  if (total.best < 17) return true;
  if (total.best > 17) return false;
  // soft 17
  if (total.isSoft && soft17Rule === 'HIT') return true;
  return false;
}

export function revealCard(card: CardValue, revealed: PlayingCard): PlayingCard {
  if (!isHidden(card)) return card;
  return revealed;
}
