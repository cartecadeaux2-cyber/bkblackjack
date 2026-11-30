import { formatCard, isHidden, type CardValue, type Suit } from '@bk/shared';

export function cardLabel(card: CardValue): string {
  return formatCard(card);
}

export function isRedSuit(card: CardValue): boolean {
  if (isHidden(card)) return false;
  return card.suit === 'HEARTS' || card.suit === 'DIAMONDS';
}

export function suitOf(card: CardValue): Suit | null {
  if (isHidden(card)) return null;
  return card.suit;
}
