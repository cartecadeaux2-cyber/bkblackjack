import {
  createEventId,
  formatCard,
  type GameState,
  type PlayingCard,
  type ZoneId,
} from '@bk/shared';
import type { Server } from 'socket.io';
import type { SessionStore } from './sessionStore.js';

export type CardSource = 'TEST' | 'GEMINI' | 'VISION' | 'MANUAL';

export interface AddDetectedCardResult {
  ok: boolean;
  reason?: string;
  autoStartedRound?: boolean;
  expected?: unknown;
  zone: ZoneId;
  card: PlayingCard;
  source: CardSource;
  state: GameState | null;
  pipeline: string[];
}

function room(sessionId: string) {
  return `session:${sessionId.toUpperCase()}`;
}

/**
 * UNIQUE entry point: camera test, Gemini, and vision all add cards here.
 * Broadcasts GAME_STATE to the dealer over WebSocket.
 */
export function addDetectedCard(
  store: SessionStore,
  io: Server,
  sessionId: string,
  zone: ZoneId,
  card: PlayingCard,
  source: CardSource,
): AddDetectedCardResult {
  const pipeline: string[] = [];
  const stamp = () => new Date().toISOString().slice(11, 19);
  const log = (step: string, detail = '') => {
    const line = `${stamp()} ${step}${detail ? ` ${detail}` : ''}`;
    pipeline.push(line);
    console.log(`[addDetectedCard] ${line}`);
  };

  log('[5] EVENT_CREATED', `CARD_DETECTED ${zone} ${formatCard(card)} source=${source}`);

  const session = store.get(sessionId);
  if (!session) {
    log('[7] EVENT_REJECTED', 'SESSION_NOT_FOUND');
    return {
      ok: false,
      reason: 'SESSION_NOT_FOUND',
      zone,
      card,
      source,
      state: null,
      pipeline,
    };
  }

  log('[6] EVENT_SENT_TO_BACKEND', `session=${session.id}`);
  log('[7] EVENT_ACCEPTED_BY_BACKEND');

  let autoStartedRound = false;
  const phase = session.engine.getState().phase;
  if (phase === 'WAITING' || phase === 'NEW_ROUND' || phase === 'RESULT') {
    const start = session.engine.startRound();
    autoStartedRound = start.ok;
    log(
      '[7b] AUTO_START_ROUND',
      `was=${phase} ok=${start.ok}${!start.ok && 'reason' in start ? ` ${start.reason}` : ''}`,
    );
  }

  const result = session.engine.receiveCard(zone, card);
  if (!result.ok) {
    const expected = session.engine.getExpectedDealTarget();
    log('[8] GAME_STATE_REJECTED', result.reason);
    log('[8b] EXPECTED', JSON.stringify(expected));
    store.logEvent(session.id, 'CARD_DETECTED_REJECTED', {
      zone,
      card,
      source,
      reason: result.reason,
      expected,
    });
    io.to(room(session.id)).emit('EVENT_IGNORED', {
      eventId: createEventId(),
      timestamp: Date.now(),
      sessionId: session.id,
      type: 'EVENT_IGNORED',
      reason: result.reason,
      originalType: 'CARD_DETECTED',
      expected,
      zone,
      card,
      source,
    });
    // Still broadcast so dealer sees current truth + message
    io.to(room(session.id)).emit('GAME_STATE', {
      eventId: createEventId(),
      timestamp: Date.now(),
      sessionId: session.id,
      type: 'GAME_STATE',
      state: session.engine.getState(),
    });
    return {
      ok: false,
      reason: result.reason,
      autoStartedRound,
      expected,
      zone,
      card,
      source,
      state: session.engine.getState(),
      pipeline,
    };
  }

  log('[8] GAME_STATE_UPDATED', `${zone} += ${formatCard(card)}`);
  store.persistState(session);
  store.logEvent(session.id, 'CARD_DETECTED', { zone, card, source });

  io.to(room(session.id)).emit('GAME_STATE', {
    eventId: createEventId(),
    timestamp: Date.now(),
    sessionId: session.id,
    type: 'GAME_STATE',
    state: session.engine.getState(),
  });
  log('[9] WEBSOCKET_EMITTED', 'GAME_STATE → room dealers/cameras');

  io.to(room(session.id)).emit('CARD_PIPELINE', {
    eventId: createEventId(),
    timestamp: Date.now(),
    sessionId: session.id,
    type: 'CARD_PIPELINE',
    zone,
    card,
    source,
    pipeline,
  });

  return {
    ok: true,
    autoStartedRound,
    zone,
    card,
    source,
    state: session.engine.getState(),
    pipeline,
  };
}
