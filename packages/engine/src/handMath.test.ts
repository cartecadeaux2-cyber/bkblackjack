import { describe, expect, it } from 'vitest';
import { computeHandTotal, dealerShouldHit, canDouble, isPair } from './handMath.js';

describe('computeHandTotal', () => {
  it('soft 17: A+6', () => {
    const t = computeHandTotal([
      { rank: 'A', suit: 'SPADES' },
      { rank: '6', suit: 'HEARTS' },
    ]);
    expect(t.best).toBe(17);
    expect(t.isSoft).toBe(true);
    expect(t.hard).toBe(7);
    expect(t.soft).toBe(17);
  });

  it('hard 17: A+6+10', () => {
    const t = computeHandTotal([
      { rank: 'A', suit: 'SPADES' },
      { rank: '6', suit: 'HEARTS' },
      { rank: '10', suit: 'CLUBS' },
    ]);
    expect(t.best).toBe(17);
    expect(t.isSoft).toBe(false);
  });

  it('blackjack A+K', () => {
    const t = computeHandTotal([
      { rank: 'A', suit: 'HEARTS' },
      { rank: 'K', suit: 'SPADES' },
    ]);
    expect(t.isBlackjack).toBe(true);
    expect(t.best).toBe(21);
  });

  it('A+A = 12 soft', () => {
    const t = computeHandTotal([
      { rank: 'A', suit: 'HEARTS' },
      { rank: 'A', suit: 'SPADES' },
    ]);
    expect(t.best).toBe(12);
    expect(t.isSoft).toBe(true);
  });

  it('21 with three cards is not blackjack', () => {
    const t = computeHandTotal([
      { rank: '7', suit: 'HEARTS' },
      { rank: '7', suit: 'SPADES' },
      { rank: '7', suit: 'CLUBS' },
    ]);
    expect(t.best).toBe(21);
    expect(t.isBlackjack).toBe(false);
  });

  it('bust', () => {
    const t = computeHandTotal([
      { rank: 'K', suit: 'HEARTS' },
      { rank: 'Q', suit: 'SPADES' },
      { rank: '5', suit: 'CLUBS' },
    ]);
    expect(t.isBust).toBe(true);
    expect(t.best).toBe(25);
  });

  it('hidden cards ignored in total', () => {
    const t = computeHandTotal([
      { rank: '10', suit: 'HEARTS' },
      { hidden: true },
    ]);
    expect(t.best).toBe(10);
    expect(t.isBlackjack).toBe(false);
  });
});

describe('dealerShouldHit', () => {
  it('hits below 17', () => {
    const t = computeHandTotal([
      { rank: '10', suit: 'HEARTS' },
      { rank: '6', suit: 'SPADES' },
    ]);
    expect(dealerShouldHit(t, 'STAND')).toBe(true);
  });

  it('stands hard 17', () => {
    const t = computeHandTotal([
      { rank: '10', suit: 'HEARTS' },
      { rank: '7', suit: 'SPADES' },
    ]);
    expect(dealerShouldHit(t, 'HIT')).toBe(false);
  });

  it('soft 17 HIT rule', () => {
    const t = computeHandTotal([
      { rank: 'A', suit: 'HEARTS' },
      { rank: '6', suit: 'SPADES' },
    ]);
    expect(dealerShouldHit(t, 'HIT')).toBe(true);
    expect(dealerShouldHit(t, 'STAND')).toBe(false);
  });
});

describe('canDouble / isPair', () => {
  it('pair of kings', () => {
    expect(
      isPair([
        { rank: 'K', suit: 'HEARTS' },
        { rank: 'K', suit: 'SPADES' },
      ]),
    ).toBe(true);
  });

  it('double 11_only', () => {
    expect(
      canDouble(
        [
          { rank: '5', suit: 'HEARTS' },
          { rank: '6', suit: 'SPADES' },
        ],
        '11_only',
        false,
        true,
      ),
    ).toBe(true);
    expect(
      canDouble(
        [
          { rank: '5', suit: 'HEARTS' },
          { rank: '5', suit: 'SPADES' },
        ],
        '11_only',
        false,
        true,
      ),
    ).toBe(false);
  });
});
