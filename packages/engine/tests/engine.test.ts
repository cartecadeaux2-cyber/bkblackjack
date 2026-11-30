import { describe, expect, it } from 'vitest';
import { DEFAULT_RULES, type SessionConfig } from '@bk/shared';
import { BlackjackEngine } from '../src/BlackjackEngine.js';

function cfg(players: SessionConfig['players'], rules = {}): SessionConfig {
  return {
    sessionId: 'TEST',
    playerCount: players.length as 1 | 2 | 3,
    players,
    rules: { ...DEFAULT_RULES, ...rules },
  };
}

describe('BlackjackEngine — full flows', () => {
  it('one player: deal, stand, dealer, win', () => {
    const engine = new BlackjackEngine(
      cfg([{ seat: 1, name: 'Thomas' }], { dealerSoft17Rule: 'STAND' }),
    );
    expect(engine.startRound().ok).toBe(true);

    // Deal: P1, D, P1, D(hole)
    expect(engine.receiveCard('PLAYER_1', { rank: '8', suit: 'SPADES' }).ok).toBe(true);
    expect(engine.receiveCard('DEALER', { rank: '10', suit: 'CLUBS' }).ok).toBe(true);
    expect(engine.receiveCard('PLAYER_1', { rank: 'K', suit: 'HEARTS' }).ok).toBe(true);
    expect(engine.receiveCard('DEALER', { hidden: true }).ok).toBe(true);

    expect(engine.getPhase()).toBe('PLAYER_TURN');
    const st = engine.getState();
    expect(st.message).toContain('THOMAS');
    expect(st.allowedActions).toContain('STAND');

    expect(engine.applyPlayerAction('STAND').ok).toBe(true);
    expect(engine.getPhase()).toBe('DEALER_TURN');

    expect(engine.revealHoleCard({ rank: '7', suit: 'DIAMONDS' }).ok).toBe(true);
    // Dealer 17 — stands
    expect(engine.getPhase()).toBe('RESULT');
    const results = engine.getResults();
    expect(results[0].total).toBe(18);
    expect(results[0].result).toBe('WIN');
  });

  it('physical remove undoes card; re-add works during deal', () => {
    const engine = new BlackjackEngine(cfg([{ seat: 1, name: 'Thomas' }]));
    engine.startRound();
    expect(engine.receiveCard('PLAYER_1', { rank: 'Q', suit: 'HEARTS' }).ok).toBe(true);
    expect(engine.getState().players[0].hands[0].cards).toHaveLength(1);
    expect(
      engine.removePhysicalCard('PLAYER_1', { rank: 'Q', suit: 'HEARTS' }).ok,
    ).toBe(true);
    expect(engine.getState().players[0].hands[0].cards).toHaveLength(0);
    expect(engine.getState().dealOrderIndex).toBe(0);
    expect(engine.receiveCard('PLAYER_1', { rank: 'Q', suit: 'HEARTS' }).ok).toBe(true);
    expect(engine.getState().players[0].hands[0].cards).toHaveLength(1);
  });

  it('auto-reveals hole from peeked physical card on dealer turn', () => {
    const engine = new BlackjackEngine(
      cfg([{ seat: 1, name: 'Thomas' }], { dealerSoft17Rule: 'STAND' }),
    );
    engine.startRound();
    engine.receiveCard('PLAYER_1', { rank: '8', suit: 'SPADES' });
    engine.receiveCard('DEALER', { rank: '10', suit: 'CLUBS' });
    engine.receiveCard('PLAYER_1', { rank: 'K', suit: 'HEARTS' });
    // Physical hole card identified at deal — stored hidden + peeked
    expect(engine.receiveCard('DEALER', { rank: '7', suit: 'DIAMONDS' }).ok).toBe(true);
    expect(engine.getState().dealer.cards.some((c) => 'hidden' in c && c.hidden)).toBe(true);
    expect(engine.getState().dealer.holeRevealed).toBe(false);

    expect(engine.applyPlayerAction('STAND').ok).toBe(true);
    // Dealer turn auto-reveals peek → 17 → RESULT
    expect(engine.getPhase()).toBe('RESULT');
    expect(engine.getState().dealer.holeRevealed).toBe(true);
    expect(engine.getResults()[0].result).toBe('WIN');
  });

  it('ignores HIT for wrong player', () => {
    const engine = new BlackjackEngine(
      cfg([
        { seat: 1, name: 'Thomas' },
        { seat: 2, name: 'Lucas' },
      ]),
    );
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: '5', suit: 'SPADES' } },
      { zone: 'PLAYER_2', card: { rank: '6', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { rank: '9', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '5', suit: 'DIAMONDS' } },
      { zone: 'PLAYER_2', card: { rank: '5', suit: 'CLUBS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    // P1 turn — HIT for seat 2 ignored
    const r = engine.applyPlayerAction('HIT', 2);
    expect(r.ok).toBe(false);
  });

  it('HIT then card then bust', () => {
    const engine = new BlackjackEngine(cfg([{ seat: 1, name: 'Thomas' }]));
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: 'K', suit: 'SPADES' } },
      { zone: 'DEALER', card: { rank: '9', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '6', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    expect(engine.applyPlayerAction('HIT').ok).toBe(true);
    expect(engine.receiveCard('PLAYER_1', { rank: 'K', suit: 'DIAMONDS' }).ok).toBe(true);
    const hand = engine.getState().players[0].hands[0];
    expect(hand.status).toBe('BUST');
    expect(engine.getPhase()).toBe('DEALER_TURN');
  });

  it('natural blackjack detected', () => {
    const engine = new BlackjackEngine(cfg([{ seat: 1, name: 'Sarah' }]));
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: 'A', suit: 'SPADES' } },
      { zone: 'DEALER', card: { rank: '9', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: 'K', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    // Player has BJ — should skip to dealer or auto
    const hand = engine.getState().players[0].hands[0];
    expect(hand.total.isBlackjack).toBe(true);
    expect(hand.status).toBe('BLACKJACK');
  });

  it('DOUBLE: one card then lock', () => {
    const engine = new BlackjackEngine(
      cfg([{ seat: 1, name: 'Thomas' }], { doubleRule: 'any_two_cards' }),
    );
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: '5', suit: 'SPADES' } },
      { zone: 'DEALER', card: { rank: '6', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '6', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    expect(engine.getState().allowedActions).toContain('DOUBLE');
    expect(engine.applyPlayerAction('DOUBLE').ok).toBe(true);
    expect(engine.receiveCard('PLAYER_1', { rank: '10', suit: 'DIAMONDS' }).ok).toBe(true);
    const hand = engine.getState().players[0].hands[0];
    expect(hand.doubled).toBe(true);
    expect(hand.bet).toBe(2);
    expect(hand.status).toBe('DOUBLED');
    expect(hand.total.best).toBe(21);
  });

  it('SPLIT pair of kings into two hands', () => {
    const engine = new BlackjackEngine(
      cfg([{ seat: 1, name: 'Lucas' }], { splitAllowed: true }),
    );
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: 'K', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { rank: '6', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: 'K', suit: 'SPADES' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    expect(engine.getState().allowedActions).toContain('SPLIT');
    expect(engine.applyPlayerAction('SPLIT').ok).toBe(true);
    expect(engine.getState().players[0].hands).toHaveLength(2);

    // Card for main A
    expect(engine.receiveCard('PLAYER_1', { rank: '5', suit: 'DIAMONDS' }).ok).toBe(true);
    expect(engine.applyPlayerAction('STAND').ok).toBe(true);

    // Card for main B
    expect(engine.receiveCard('PLAYER_1', { rank: '9', suit: 'CLUBS' }).ok).toBe(true);
    expect(engine.applyPlayerAction('STAND').ok).toBe(true);
    expect(engine.getPhase()).toBe('DEALER_TURN');
  });

  it('three players deal order — never waits for missing seats with 1 player', () => {
    const engine = new BlackjackEngine(cfg([{ seat: 1, name: 'Solo' }]));
    engine.startRound();
    const e1 = engine.getExpectedDealTarget();
    expect(e1?.kind).toBe('player');
    expect(e1?.seat).toBe(1);
    engine.receiveCard('PLAYER_1', { rank: '2', suit: 'CLUBS' });
    expect(engine.getExpectedDealTarget()?.kind).toBe('dealer');
  });

  it('refuses STAND after already standing', () => {
    const engine = new BlackjackEngine(cfg([{ seat: 1, name: 'Thomas' }]));
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: '9', suit: 'SPADES' } },
      { zone: 'DEALER', card: { rank: '5', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '9', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    engine.applyPlayerAction('STAND');
    const r = engine.applyPlayerAction('STAND', 1);
    expect(r.ok).toBe(false);
  });

  it('soft 17 dealer HIT', () => {
    const engine = new BlackjackEngine(
      cfg([{ seat: 1, name: 'Thomas' }], { dealerSoft17Rule: 'HIT' }),
    );
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: '10', suit: 'SPADES' } },
      { zone: 'DEALER', card: { rank: 'A', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '9', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    engine.applyPlayerAction('STAND');
    engine.revealHoleCard({ rank: '6', suit: 'DIAMONDS' });
    expect(engine.getState().dealer.status).toBe('WAITING_CARD');
    engine.receiveCard('DEALER', { rank: '3', suit: 'SPADES' });
    // 20 — stand → result
    expect(engine.getPhase()).toBe('RESULT');
  });

  it('PUSH', () => {
    const engine = new BlackjackEngine(cfg([{ seat: 1, name: 'Thomas' }]));
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: '10', suit: 'SPADES' } },
      { zone: 'DEALER', card: { rank: '9', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '8', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    engine.applyPlayerAction('STAND');
    engine.revealHoleCard({ rank: '9', suit: 'DIAMONDS' });
    expect(engine.getResults()[0].result).toBe('PUSH');
  });

  it('dealer bust → DEALER_BUST', () => {
    const engine = new BlackjackEngine(cfg([{ seat: 1, name: 'Thomas' }]));
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: '10', suit: 'SPADES' } },
      { zone: 'DEALER', card: { rank: '6', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '8', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    engine.applyPlayerAction('STAND');
    engine.revealHoleCard({ rank: '10', suit: 'DIAMONDS' });
    // 16 — hits
    expect(engine.getState().dealer.status).toBe('WAITING_CARD');
    engine.receiveCard('DEALER', { rank: 'K', suit: 'SPADES' });
    expect(engine.getResults()[0].result).toBe('DEALER_BUST');
  });
});
