import {
  type CardValue,
  type GameLogEntry,
  type GamePhase,
  type GameState,
  type HandState,
  type PlayerAction,
  type PlayerState,
  type PlayingCard,
  type RoundResult,
  type SessionConfig,
  type ZoneId,
  DEFAULT_RULES,
  createEventId,
  formatCard,
  isHidden,
  isPlayingCard,
} from '@bk/shared';
import {
  canDouble,
  computeHandTotal,
  dealerShouldHit,
  isPair,
} from './handMath.js';

function seatZone(seat: 1 | 2 | 3): ZoneId {
  return `PLAYER_${seat}` as ZoneId;
}

function emptyTotal() {
  return computeHandTotal([]);
}

function makeHand(
  playerId: string,
  bet = 0,
  extras: Partial<HandState> = {},
): HandState {
  const cards: CardValue[] = extras.cards ?? [];
  return {
    id: extras.id ?? `hand_${createEventId()}`,
    playerId,
    cards,
    status: extras.status ?? (cards.length ? 'DEALING' : 'EMPTY'),
    bet,
    fromSplit: extras.fromSplit ?? false,
    fromSplitAces: extras.fromSplitAces ?? false,
    doubled: extras.doubled ?? false,
    result: extras.result,
    total: computeHandTotal(cards),
  };
}

export type EngineCommandResult =
  | { ok: true; state: GameState; ignored?: false }
  | { ok: false; state: GameState; reason: string; ignored: true };

export class BlackjackEngine {
  private state: GameState;
  /** Internal peek of hole card value (UI stays hidden until dealer turn). */
  private holePeek: PlayingCard | null = null;

  constructor(config: SessionConfig) {
    this.state = BlackjackEngine.createInitialState(config);
  }

  static createInitialState(config: SessionConfig): GameState {
    const rules = { ...DEFAULT_RULES, ...config.rules };
    const players: PlayerState[] = config.players
      .slice(0, config.playerCount)
      .map((p) => ({
        id: `player_${p.seat}`,
        seat: p.seat,
        name: p.name,
        zone: seatZone(p.seat),
        hands: [makeHand(`player_${p.seat}`)],
        activeHandIndex: 0,
      }));

    return {
      sessionId: config.sessionId,
      phase: 'WAITING',
      config: { ...config, rules },
      players,
      dealer: {
        cards: [],
        status: 'EMPTY',
        total: emptyTotal(),
        holeRevealed: false,
      },
      activeSeat: null,
      activeHandId: null,
      dealOrderIndex: 0,
      roundNumber: 0,
      eventLog: [],
      allowedActions: [],
      message: 'En attente — configurez la table puis démarrez',
      updatedAt: Date.now(),
    };
  }

  getState(): GameState {
    return structuredClone(this.state);
  }

  /** Replace rules mid-session before a round. */
  updateRules(partial: Partial<SessionConfig['rules']>): EngineCommandResult {
    if (this.state.phase !== 'WAITING' && this.state.phase !== 'NEW_ROUND' && this.state.phase !== 'RESULT') {
      return this.ignore('Cannot update rules during an active round');
    }
    this.state.config.rules = { ...this.state.config.rules, ...partial };
    this.touch('Rules updated');
    return this.ok();
  }

  startRound(bets?: Record<number, number>): EngineCommandResult {
    if (
      this.state.phase !== 'WAITING' &&
      this.state.phase !== 'NEW_ROUND' &&
      this.state.phase !== 'RESULT'
    ) {
      return this.ignore(`Cannot start round in phase ${this.state.phase}`);
    }

    this.state.roundNumber += 1;
    for (const player of this.state.players) {
      const bet = bets?.[player.seat] ?? 1;
      player.hands = [makeHand(player.id, bet)];
      player.activeHandIndex = 0;
    }
    this.state.dealer = {
      cards: [],
      status: 'DEALING',
      total: emptyTotal(),
      holeRevealed: false,
    };
    this.holePeek = null;
    this.state.dealOrderIndex = 0;
    this.state.phase = 'INITIAL_DEAL';
    this.state.activeSeat = null;
    this.state.activeHandId = null;
    this.state.allowedActions = [];
    this.log('ROUND_START', `Round ${this.state.roundNumber} — initial deal`);
    this.touch('Distribution initiale — posez les cartes dans l’ordre');
    return this.ok();
  }

  /**
   * Expected deal sequence for initial deal:
   * for each pass 0..1: each player seat then dealer.
   * Hole card mode: second dealer card is hidden.
   */
  getExpectedDealTarget(): { kind: 'player' | 'dealer'; seat?: number; handId?: string; hidden?: boolean } | null {
    if (this.state.phase !== 'INITIAL_DEAL') return null;
    const players = this.state.players;
    const totalSlots = players.length + 1; // + dealer
    const index = this.state.dealOrderIndex;
    const maxCards = totalSlots * 2;
    if (index >= maxCards) return null;

    const pass = Math.floor(index / totalSlots);
    const slot = index % totalSlots;
    if (slot < players.length) {
      const player = players[slot];
      return { kind: 'player', seat: player.seat, handId: player.hands[0].id };
    }
    const hidden =
      this.state.config.rules.holeCardMode === 'hole_card' && pass === 1;
    return { kind: 'dealer', hidden };
  }

  /** Camera / manual: a confirmed card appeared in a zone. */
  receiveCard(
    zone: ZoneId,
    card: CardValue,
    opts: { trackingId?: string; forceHandId?: string } = {},
  ): EngineCommandResult {
    if (zone.startsWith('BET_')) {
      return this.ignore('Bet zones do not accept cards');
    }

    if (this.state.phase === 'INITIAL_DEAL') {
      return this.receiveInitialDealCard(zone, card);
    }

    if (this.state.phase === 'PLAYER_TURN') {
      return this.receivePlayerHitCard(zone, card, opts.forceHandId);
    }

    if (this.state.phase === 'DEALER_TURN') {
      return this.receiveDealerCard(zone, card);
    }

    return this.ignore(`Cards not accepted in phase ${this.state.phase}`);
  }

  /**
   * Physical card removed from a zone before end of round.
   * If `card` is set, remove last matching instance; else clear the zone hand.
   * Re-placing the card later will go through receiveCard again.
   */
  removePhysicalCard(
    zone: ZoneId,
    card?: PlayingCard | null,
  ): EngineCommandResult {
    if (
      this.state.phase !== 'INITIAL_DEAL' &&
      this.state.phase !== 'PLAYER_TURN' &&
      this.state.phase !== 'DEALER_TURN'
    ) {
      return this.ignore(`Cannot remove cards in phase ${this.state.phase}`);
    }

    let removed = 0;

    if (zone === 'DEALER') {
      removed = this.spliceCards(this.state.dealer.cards, card);
      if (removed && card) {
        // clearing matching hole peek
        if (
          this.holePeek &&
          this.holePeek.rank === card.rank &&
          this.holePeek.suit === card.suit
        ) {
          this.holePeek = null;
        }
      }
      if (removed && !card) {
        this.holePeek = null;
        this.state.dealer.holeRevealed = false;
      }
      this.state.dealer.total = computeHandTotal(this.state.dealer.cards);
      if (!this.state.dealer.cards.length) {
        this.state.dealer.status =
          this.state.phase === 'INITIAL_DEAL' ? 'DEALING' : 'EMPTY';
      }
    } else {
      const player = this.state.players.find((p) => p.zone === zone);
      if (!player) return this.ignore(`No player for zone ${zone}`);
      const hand =
        player.hands.find((h) => h.id === this.state.activeHandId) ??
        player.hands[0];
      if (!hand) return this.ignore('No hand');
      removed = this.spliceCards(hand.cards, card);
      hand.total = computeHandTotal(hand.cards);
      if (!hand.cards.length) {
        hand.status =
          this.state.phase === 'INITIAL_DEAL' ? 'DEALING' : 'EMPTY';
      } else if (hand.total.isBust) {
        hand.status = 'BUST';
      } else if (hand.status === 'BUST') {
        hand.status =
          this.state.phase === 'PLAYER_TURN' &&
          player.seat === this.state.activeSeat
            ? 'ACTIVE'
            : 'STANDING';
      }
      if (
        this.state.phase === 'PLAYER_TURN' &&
        player.seat === this.state.activeSeat &&
        hand.id === this.state.activeHandId &&
        hand.status === 'ACTIVE'
      ) {
        this.state.allowedActions = this.computeAllowedActions(player, hand);
      }
    }

    if (!removed) {
      return this.ignore('No matching card to remove');
    }

    if (this.state.phase === 'INITIAL_DEAL') {
      this.state.dealOrderIndex = Math.max(
        0,
        this.state.dealOrderIndex - removed,
      );
      const expected = this.getExpectedDealTarget();
      if (expected?.kind === 'player') {
        const p = this.state.players.find((x) => x.seat === expected.seat)!;
        this.touch(`Distribution — carte pour ${p.name}`);
      } else if (expected?.kind === 'dealer') {
        this.touch(
          expected.hidden
            ? 'Distribution — carte cachée banque'
            : 'Distribution — carte banque',
        );
      } else {
        this.touch('Distribution — continuez');
      }
    }

    this.log(
      'CARD',
      card
        ? `Removed ${formatCard(card)} from ${zone}`
        : `Cleared cards from ${zone}`,
    );
    return this.ok();
  }

  /** Remove last match of `card`, or all cards if card is null/undefined. */
  private spliceCards(
    cards: CardValue[],
    card?: PlayingCard | null,
  ): number {
    if (!card) {
      const n = cards.length;
      cards.length = 0;
      return n;
    }
    for (let i = cards.length - 1; i >= 0; i--) {
      const c = cards[i];
      if (isPlayingCard(c) && c.rank === card.rank && c.suit === card.suit) {
        cards.splice(i, 1);
        return 1;
      }
    }
    // Hole placeholder: if removing a peeked card that was stored as hidden
    if (this.holePeek && this.holePeek.rank === card.rank && this.holePeek.suit === card.suit) {
      const hi = cards.findIndex(isHidden);
      if (hi >= 0) {
        cards.splice(hi, 1);
        this.holePeek = null;
        return 1;
      }
    }
    return 0;
  }

  private receiveInitialDealCard(zone: ZoneId, card: CardValue): EngineCommandResult {
    const expected = this.getExpectedDealTarget();
    if (!expected) {
      return this.ignore('Initial deal already complete');
    }

    if (expected.kind === 'player') {
      if (zone !== seatZone(expected.seat as 1 | 2 | 3)) {
        return this.ignore(
          `Expected card for P${expected.seat}, got zone ${zone}`,
        );
      }
      if (isHidden(card)) {
        return this.ignore('Player cards cannot be hidden during deal');
      }
      const player = this.state.players.find((p) => p.seat === expected.seat)!;
      const hand = player.hands[0];
      hand.cards.push(card);
      hand.total = computeHandTotal(hand.cards);
      hand.status = hand.cards.length >= 2 ? 'DEALING' : 'DEALING';
      this.state.dealOrderIndex += 1;
      this.log(
        'CARD',
        `${player.name} received ${formatCard(card)}`,
      );
    } else {
      if (zone !== 'DEALER') {
        return this.ignore(`Expected dealer card, got zone ${zone}`);
      }
      const toAdd: CardValue =
        expected.hidden && isPlayingCard(card)
          ? { hidden: true }
          : expected.hidden
            ? { hidden: true }
            : card;
      // Hole card: store as hidden for UI, keep real value internally for auto-reveal
      if (expected.hidden) {
        this.state.dealer.cards.push({ hidden: true });
        if (isPlayingCard(card)) {
          this.holePeek = card;
          this.log('CARD', 'Dealer received hole card (hidden, peeked)');
        } else {
          this.log('CARD', 'Dealer received hole card');
        }
      } else {
        if (isHidden(toAdd)) {
          return this.ignore('First dealer card must be visible');
        }
        this.state.dealer.cards.push(toAdd);
        this.log('CARD', `Dealer received ${formatCard(toAdd)}`);
      }
      this.state.dealer.total = computeHandTotal(this.state.dealer.cards);
      this.state.dealOrderIndex += 1;
    }

    this.afterInitialDealProgress();
    return this.ok();
  }

  private afterInitialDealProgress(): void {
    const expected = this.getExpectedDealTarget();
    if (expected) {
      if (expected.kind === 'player') {
        const p = this.state.players.find((x) => x.seat === expected.seat)!;
        this.touch(`Distribution — carte pour ${p.name}`);
      } else {
        this.touch(
          expected.hidden
            ? 'Distribution — carte cachée banque'
            : 'Distribution — carte banque',
        );
      }
      return;
    }

    // Deal complete — evaluate naturals
    for (const player of this.state.players) {
      for (const hand of player.hands) {
        hand.total = computeHandTotal(hand.cards);
        if (hand.total.isBlackjack) {
          hand.status = 'BLACKJACK';
        } else {
          hand.status = 'ACTIVE';
        }
      }
    }
    this.state.dealer.total = computeHandTotal(this.state.dealer.cards);
    if (
      this.state.dealer.cards.length === 2 &&
      this.state.dealer.cards.every(isPlayingCard) &&
      this.state.dealer.total.isBlackjack
    ) {
      this.state.dealer.status = 'BLACKJACK';
      this.finishRoundAgainstDealer();
      return;
    }

    // If dealer upcard + hole unknown, check player BJ vs later
    this.beginPlayerTurns();
  }

  private beginPlayerTurns(): void {
    // Skip players with blackjack
    const first = this.findNextPlayableHand(null);
    if (!first) {
      this.startDealerTurn();
      return;
    }
    this.state.phase = 'PLAYER_TURN';
    this.setActiveHand(first.player, first.hand);
  }

  private findNextPlayableHand(
    after: { playerId: string; handId: string } | null,
  ): { player: PlayerState; hand: HandState } | null {
    const flat: Array<{ player: PlayerState; hand: HandState }> = [];
    for (const player of this.state.players) {
      for (const hand of player.hands) {
        flat.push({ player, hand });
      }
    }

    let start = 0;
    if (after) {
      const idx = flat.findIndex(
        (f) => f.player.id === after.playerId && f.hand.id === after.handId,
      );
      start = idx + 1;
    }

    for (let i = start; i < flat.length; i++) {
      const { player, hand } = flat[i];
      if (
        hand.status === 'ACTIVE' ||
        hand.status === 'WAITING_CARD' ||
        hand.status === 'DEALING'
      ) {
        if (hand.status === 'DEALING') hand.status = 'ACTIVE';
        if (hand.total.isBlackjack) {
          hand.status = 'BLACKJACK';
          continue;
        }
        if (hand.total.isBust) {
          hand.status = 'BUST';
          continue;
        }
        return { player, hand };
      }
    }
    return null;
  }

  private setActiveHand(player: PlayerState, hand: HandState): void {
    this.state.activeSeat = player.seat;
    this.state.activeHandId = hand.id;
    player.activeHandIndex = player.hands.findIndex((h) => h.id === hand.id);
    // Do not clobber WAITING_CARD / DEALING — those await a physical card first.
    if (hand.status === 'WAITING_CARD' || hand.status === 'DEALING') {
      this.state.allowedActions = [];
      this.touch(
        hand.status === 'WAITING_CARD' || hand.cards.length < 2
          ? `Carte attendue — ${player.name}`
          : `À ${player.name.toUpperCase()} DE JOUER`,
      );
      this.log('TURN', `Tour de ${player.name} (${hand.id}) — waiting card`);
      return;
    }
    hand.status = 'ACTIVE';
    this.state.allowedActions = this.computeAllowedActions(player, hand);
    this.touch(`À ${player.name.toUpperCase()} DE JOUER`);
    this.log('TURN', `Tour de ${player.name} (${hand.id})`);
  }

  private computeAllowedActions(
    player: PlayerState,
    hand: HandState,
  ): PlayerAction[] {
    if (hand.status !== 'ACTIVE') return [];
    if (hand.total.isBlackjack || hand.total.best === 21) {
      return ['STAND'];
    }
    const rules = this.state.config.rules;
    const actions: PlayerAction[] = ['HIT', 'STAND'];

    if (
      canDouble(
        hand.cards,
        rules.doubleRule,
        hand.fromSplit,
        rules.doubleAfterSplit,
      ) &&
      !hand.doubled
    ) {
      actions.push('DOUBLE');
    }

    if (rules.splitAllowed && isPair(hand.cards)) {
      const splitCount = player.hands.length - 1;
      const isAces =
        isPlayingCard(hand.cards[0]) && hand.cards[0].rank === 'A';
      if (isAces && !rules.splitAces) {
        // no split
      } else if (splitCount >= rules.maxSplits) {
        // no more
      } else if (hand.fromSplit && !rules.resplitAllowed) {
        // no resplit
      } else {
        actions.push('SPLIT');
      }
    }

    if (rules.surrenderAllowed && hand.cards.length === 2 && !hand.fromSplit) {
      actions.push('SURRENDER');
    }

    return actions;
  }

  applyPlayerAction(action: PlayerAction, seat?: number, handId?: string): EngineCommandResult {
    if (this.state.phase !== 'PLAYER_TURN') {
      return this.ignore(`No player action in phase ${this.state.phase}`);
    }

    const player = this.state.players.find(
      (p) => p.seat === (seat ?? this.state.activeSeat),
    );
    if (!player) return this.ignore('Unknown player');

    if (this.state.activeSeat !== player.seat) {
      return this.ignore(`Not ${player.name}'s turn`);
    }

    const hand =
      player.hands.find((h) => h.id === (handId ?? this.state.activeHandId)) ??
      null;
    if (!hand) return this.ignore('Unknown hand');
    if (hand.id !== this.state.activeHandId) {
      return this.ignore('Not the active hand');
    }

    if (!this.state.allowedActions.includes(action)) {
      return this.ignore(`Action ${action} not allowed`);
    }

    switch (action) {
      case 'HIT':
        hand.status = 'WAITING_CARD';
        this.state.allowedActions = [];
        this.log('ACTION', `${player.name} HIT`);
        this.touch(`HIT — attente d’une carte pour ${player.name}`);
        return this.ok();
      case 'STAND':
        hand.status = 'STANDING';
        this.log('ACTION', `${player.name} STAND`);
        this.advanceAfterHandDone(player, hand);
        return this.ok();
      case 'DOUBLE':
        hand.doubled = true;
        hand.bet *= 2;
        hand.status = 'WAITING_CARD';
        this.state.allowedActions = [];
        this.log('ACTION', `${player.name} DOUBLE`);
        this.touch(`DOUBLE — une carte pour ${player.name}`);
        return this.ok();
      case 'SPLIT':
        return this.performSplit(player, hand);
      case 'SURRENDER':
        hand.status = 'FINISHED';
        hand.result = 'LOSS';
        this.log('ACTION', `${player.name} SURRENDER`);
        this.advanceAfterHandDone(player, hand);
        return this.ok();
      default:
        return this.ignore(`Unknown action ${action}`);
    }
  }

  private performSplit(player: PlayerState, hand: HandState): EngineCommandResult {
    const [c1, c2] = hand.cards;
    if (!isPlayingCard(c1) || !isPlayingCard(c2)) {
      return this.ignore('Cannot split non-visible cards');
    }
    const isAces = c1.rank === 'A';
    hand.cards = [c1];
    hand.total = computeHandTotal(hand.cards);
    hand.fromSplit = true;
    hand.fromSplitAces = isAces;
    hand.status = 'WAITING_CARD';

    const handB = makeHand(player.id, hand.bet, {
      cards: [c2],
      fromSplit: true,
      fromSplitAces: isAces,
      status: 'WAITING_CARD',
    });
    // Will deal to A first, then play A, then B
    // Mark B as waiting for first card after A is done dealing — simplify:
    // Both need one card; deal to hand A first.
    handB.status = 'DEALING'; // waiting in queue for first card after A gets card
    player.hands.splice(player.activeHandIndex + 1, 0, handB);

    this.state.allowedActions = [];
    this.log('ACTION', `${player.name} SPLIT → MAIN A / MAIN B`);
    this.touch(`SPLIT ${player.name} — carte pour MAIN A`);
    // Keep active on hand A waiting card
    this.state.activeHandId = hand.id;
    return this.ok();
  }

  private receivePlayerHitCard(
    zone: ZoneId,
    card: CardValue,
    forceHandId?: string,
  ): EngineCommandResult {
    const player = this.state.players.find((p) => p.zone === zone);
    if (!player) {
      if (zone === 'DEALER') return this.ignore('Unexpected dealer card during player turn');
      return this.ignore(`No player for zone ${zone}`);
    }
    if (player.seat !== this.state.activeSeat) {
      return this.ignore(`Card in ${zone} but active seat is P${this.state.activeSeat}`);
    }

    const hand =
      player.hands.find((h) => h.id === (forceHandId ?? this.state.activeHandId)) ??
      null;
    if (!hand) return this.ignore('No active hand');
    if (hand.status !== 'WAITING_CARD' && hand.status !== 'DEALING') {
      return this.ignore(`Hand not waiting for a card (${hand.status})`);
    }

    // Split aces: only face-up cards
    if (isHidden(card) && !hand.doubled) {
      // Allow HIDDEN only for double face-down house rule — store as hidden
      hand.cards.push({ hidden: true });
    } else if (isHidden(card) && hand.doubled) {
      hand.cards.push({ hidden: true });
    } else {
      hand.cards.push(card);
    }

    hand.total = computeHandTotal(hand.cards);
    this.log(
      'CARD',
      `${player.name} received ${formatCard(card)} (total ${hand.total.best})`,
    );

    if (hand.doubled) {
      hand.status = hand.total.isBust ? 'BUST' : 'DOUBLED';
      this.advanceAfterHandDone(player, hand);
      return this.ok();
    }

    if (hand.fromSplitAces) {
      const limit = this.state.config.rules.cardsAfterSplitAces;
      // After split aces, usually one card then auto-stand
      if (hand.cards.length >= 1 + limit) {
        hand.status = hand.total.isBust ? 'BUST' : 'STANDING';
        this.advanceAfterHandDone(player, hand);
        return this.ok();
      }
    }

    if (hand.total.isBust) {
      hand.status = 'BUST';
      this.log('BUST', `${player.name} BUST (${hand.total.best})`);
      this.advanceAfterHandDone(player, hand);
      return this.ok();
    }

    if (hand.total.best === 21) {
      hand.status = 'STANDING';
      this.advanceAfterHandDone(player, hand);
      return this.ok();
    }

    // If this was the first card after split (hand was WAITING_CARD from split)
    if (hand.fromSplit && hand.cards.length === 2 && hand.status === 'WAITING_CARD') {
      // activate play on this hand
      hand.status = 'ACTIVE';
      // Also check if next split hand still needs first card
      this.setActiveHand(player, hand);
      return this.ok();
    }

    hand.status = 'ACTIVE';
    this.setActiveHand(player, hand);
    return this.ok();
  }

  private advanceAfterHandDone(player: PlayerState, hand: HandState): void {
    // If split sibling still needs initial card
    const pendingDeal = player.hands.find(
      (h) => h.status === 'DEALING' || (h.status === 'WAITING_CARD' && h.cards.length === 1 && h.fromSplit),
    );
    // After finishing hand A post-split, deal to hand B if it only has 1 card
    const needsCard = player.hands.find(
      (h) =>
        h.id !== hand.id &&
        h.fromSplit &&
        h.cards.length === 1 &&
        (h.status === 'DEALING' || h.status === 'WAITING_CARD' || h.status === 'ACTIVE'),
    );

    if (needsCard && needsCard.cards.length === 1) {
      needsCard.status = 'WAITING_CARD';
      this.setActiveHand(player, needsCard);
      this.state.allowedActions = [];
      this.touch(`SPLIT — carte pour ${player.name} MAIN B`);
      return;
    }

    void pendingDeal;

    const next = this.findNextPlayableHand({
      playerId: player.id,
      handId: hand.id,
    });
    if (!next) {
      this.startDealerTurn();
      return;
    }
    this.setActiveHand(next.player, next.hand);
  }

  private startDealerTurn(): void {
    // If all players busted / finished without live hands, dealer may still play or skip
    const anyLive = this.state.players.some((p) =>
      p.hands.some(
        (h) =>
          h.status === 'STANDING' ||
          h.status === 'DOUBLED' ||
          h.status === 'BLACKJACK' ||
          h.status === 'ACTIVE',
      ),
    );

    const onlyBjOrBust = this.state.players.every((p) =>
      p.hands.every(
        (h) => h.status === 'BUST' || h.status === 'BLACKJACK' || h.status === 'FINISHED',
      ),
    );

    this.state.phase = 'DEALER_TURN';
    this.state.activeSeat = null;
    this.state.activeHandId = null;
    this.state.allowedActions = [];
    this.state.dealer.status = 'ACTIVE';
    this.log('TURN', 'Dealer turn');

    // Auto-reveal from internal peek (camera already saw the physical card at deal)
    if (this.holePeek && this.state.dealer.cards.some(isHidden)) {
      const peek = this.holePeek;
      this.holePeek = null;
      this.revealHoleCard(peek);
      return;
    }

    if (!anyLive || onlyBjOrBust) {
      this.touch('Tour banque — révélez la carte cachée');
      return;
    }

    this.touch('Tour banque — révélez la carte cachée');
  }

  revealHoleCard(card: PlayingCard): EngineCommandResult {
    if (this.state.phase !== 'DEALER_TURN') {
      return this.ignore('Hole reveal only during dealer turn');
    }
    const idx = this.state.dealer.cards.findIndex(isHidden);
    if (idx === -1) {
      // Already revealed or no hole — accept as noop if already playing
      if (this.state.dealer.holeRevealed) {
        return this.continueDealerPlay();
      }
      return this.ignore('No hole card to reveal');
    }
    this.state.dealer.cards[idx] = card;
    this.state.dealer.holeRevealed = true;
    this.state.dealer.total = computeHandTotal(this.state.dealer.cards);
    this.log('CARD', `Dealer reveals ${formatCard(card)}`);
    return this.continueDealerPlay();
  }

  private receiveDealerCard(zone: ZoneId, card: CardValue): EngineCommandResult {
    if (zone !== 'DEALER') {
      return this.ignore('Dealer turn expects DEALER zone');
    }
    if (!this.state.dealer.holeRevealed && this.state.dealer.cards.some(isHidden)) {
      if (isPlayingCard(card)) {
        return this.revealHoleCard(card);
      }
      return this.ignore('Reveal hole with a visible card');
    }
    if (isHidden(card)) {
      return this.ignore('Dealer hit cards must be visible');
    }
    if (this.state.dealer.status !== 'WAITING_CARD' && this.state.dealer.status !== 'ACTIVE') {
      // Auto-accept hits when dealer should hit
      if (!dealerShouldHit(this.state.dealer.total, this.state.config.rules.dealerSoft17Rule)) {
        return this.ignore('Dealer should not take more cards');
      }
    }

    this.state.dealer.cards.push(card);
    this.state.dealer.total = computeHandTotal(this.state.dealer.cards);
    this.state.dealer.status = 'ACTIVE';
    this.log('CARD', `Dealer received ${formatCard(card)} (total ${this.state.dealer.total.best})`);
    return this.continueDealerPlay();
  }

  private continueDealerPlay(): EngineCommandResult {
    const total = this.state.dealer.total;
    if (total.isBust) {
      this.state.dealer.status = 'BUST';
      this.finishRoundAgainstDealer();
      return this.ok();
    }

    if (dealerShouldHit(total, this.state.config.rules.dealerSoft17Rule)) {
      this.state.dealer.status = 'WAITING_CARD';
      this.touch('Banque tire — posez une carte');
      this.state.allowedActions = [];
      return this.ok();
    }

    this.state.dealer.status = 'STANDING';
    this.finishRoundAgainstDealer();
    return this.ok();
  }

  /** Dealer UI can force stand after reveal if needed. */
  dealerStand(): EngineCommandResult {
    if (this.state.phase !== 'DEALER_TURN') {
      return this.ignore('Not dealer turn');
    }
    this.state.dealer.status = 'STANDING';
    this.finishRoundAgainstDealer();
    return this.ok();
  }

  private finishRoundAgainstDealer(): void {
    const dealer = this.state.dealer;
    const dealerBj = dealer.total.isBlackjack;
    const dealerBust = dealer.total.isBust;
    const dealerTotal = dealer.total.best;

    for (const player of this.state.players) {
      for (const hand of player.hands) {
        if (hand.result) continue;
        if (hand.status === 'BUST') {
          hand.result = 'BUST';
          continue;
        }
        if (hand.status === 'FINISHED') continue;

        if (hand.total.isBlackjack && hand.cards.length === 2 && !hand.fromSplit) {
          hand.result = dealerBj ? 'PUSH' : 'BLACKJACK';
          hand.status = 'BLACKJACK';
          continue;
        }

        if (dealerBj && !(hand.total.isBlackjack && hand.cards.length === 2)) {
          hand.result = 'LOSS';
          continue;
        }

        if (dealerBust) {
          hand.result = 'DEALER_BUST';
          continue;
        }

        if (hand.total.best > dealerTotal) hand.result = 'WIN';
        else if (hand.total.best < dealerTotal) hand.result = 'LOSS';
        else hand.result = 'PUSH';
      }
    }

    this.state.phase = 'RESULT';
    this.state.activeSeat = null;
    this.state.activeHandId = null;
    this.state.allowedActions = [];
    this.touch('Fin de manche — résultats');
    this.log('RESULT', this.formatResults());
  }

  private formatResults(): string {
    return this.state.players
      .map((p) =>
        p.hands
          .map(
            (h) =>
              `${p.name}${p.hands.length > 1 ? ` (${h.id.slice(-4)})` : ''}: ${h.total.best} ${h.result}`,
          )
          .join(', '),
      )
      .join(' | ');
  }

  nextRound(): EngineCommandResult {
    if (this.state.phase !== 'RESULT' && this.state.phase !== 'NEW_ROUND') {
      return this.ignore('Round not finished');
    }
    this.state.phase = 'NEW_ROUND';
    this.touch('Prêt pour une nouvelle manche');
    return this.startRound();
  }

  /** Manual correction: replace a card in a hand. */
  correctCard(
    target: { seat?: number; dealer?: boolean; handId?: string; cardIndex: number },
    card: CardValue,
  ): EngineCommandResult {
    if (target.dealer) {
      if (
        target.cardIndex < 0 ||
        target.cardIndex >= this.state.dealer.cards.length
      ) {
        return this.ignore('Invalid dealer card index');
      }
      this.state.dealer.cards[target.cardIndex] = card;
      if (isPlayingCard(card) && isHidden(this.state.dealer.cards[target.cardIndex])) {
        // already replaced
      }
      this.state.dealer.holeRevealed = !this.state.dealer.cards.some(isHidden);
      this.state.dealer.total = computeHandTotal(this.state.dealer.cards);
      this.log('CORRECT', `Dealer card[${target.cardIndex}] → ${formatCard(card)}`);
      this.recomputeDerived();
      return this.ok();
    }

    const player = this.state.players.find((p) => p.seat === target.seat);
    if (!player) return this.ignore('Unknown seat');
    const hand =
      player.hands.find((h) => h.id === target.handId) ?? player.hands[0];
    if (target.cardIndex < 0 || target.cardIndex >= hand.cards.length) {
      return this.ignore('Invalid card index');
    }
    hand.cards[target.cardIndex] = card;
    hand.total = computeHandTotal(hand.cards);
    if (hand.total.isBust) hand.status = 'BUST';
    else if (hand.total.isBlackjack && hand.cards.length === 2) hand.status = 'BLACKJACK';
    this.log(
      'CORRECT',
      `${player.name} card[${target.cardIndex}] → ${formatCard(card)}`,
    );
    if (this.state.phase === 'PLAYER_TURN' && hand.id === this.state.activeHandId) {
      this.state.allowedActions = this.computeAllowedActions(player, hand);
    }
    this.touch('Correction appliquée');
    return this.ok();
  }

  /** Simulation helper: inject full deal ignoring camera order checks carefully. */
  simulateDeal(sequence: Array<{ zone: ZoneId; card: CardValue }>): EngineCommandResult {
    const start = this.startRound();
    if (!start.ok) return start;
    for (const step of sequence) {
      const r = this.receiveCard(step.zone, step.card);
      if (!r.ok) return r;
    }
    return this.ok();
  }

  private recomputeDerived(): void {
    for (const player of this.state.players) {
      for (const hand of player.hands) {
        hand.total = computeHandTotal(hand.cards);
      }
    }
    this.state.dealer.total = computeHandTotal(this.state.dealer.cards);
  }

  private log(type: string, message: string): void {
    const entry: GameLogEntry = {
      id: createEventId(),
      timestamp: Date.now(),
      message,
      type,
    };
    this.state.eventLog = [...this.state.eventLog.slice(-200), entry];
  }

  private touch(message: string): void {
    this.state.message = message;
    this.state.updatedAt = Date.now();
  }

  private ok(): EngineCommandResult {
    this.state.updatedAt = Date.now();
    return { ok: true, state: this.getState() };
  }

  private ignore(reason: string): EngineCommandResult {
    this.log('IGNORED', reason);
    return { ok: false, state: this.getState(), reason, ignored: true };
  }

  /** Expose phase for tests */
  getPhase(): GamePhase {
    return this.state.phase;
  }

  getResults(): Array<{ name: string; result?: RoundResult; total: number }> {
    const out: Array<{ name: string; result?: RoundResult; total: number }> = [];
    for (const p of this.state.players) {
      for (const h of p.hands) {
        out.push({ name: p.name, result: h.result, total: h.total.best });
      }
    }
    return out;
  }
}
