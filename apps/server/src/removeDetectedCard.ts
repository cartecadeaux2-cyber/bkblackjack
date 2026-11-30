import {
  createEventId,
  formatCard,
  type GameState,
  type PlayingCard,
  type ZoneId,
} from '@bk/shared';
import type { Server } from 'socket.io';
import type { SessionStore } from './sessionStore.js';

function room(sessionId: string) {
  return `session:${sessionId.toUpperCase()}`;
}

/**
 * Physical card left the zone — remove from engine hand (can be re-added later).
 */
export function removeDetectedCard(
  store: SessionStore,
  io: Server,
  sessionId: string,
  zone: ZoneId,
  card?: PlayingCard | null,
): {
  ok: boolean;
  reason?: string;
  zone: ZoneId;
  state: GameState | null;
} {
  const session = store.get(sessionId);
  if (!session) {
    return { ok: false, reason: 'SESSION_NOT_FOUND', zone, state: null };
  }

  const result = session.engine.removePhysicalCard(zone, card ?? null);
  if (!result.ok) {
    console.log(
      `[removeDetectedCard] ${zone} ${card ? formatCard(card) : 'ALL'} rejected: ${result.reason}`,
    );
    return {
      ok: false,
      reason: result.reason,
      zone,
      state: session.engine.getState(),
    };
  }

  console.log(
    `[removeDetectedCard] ${zone} removed ${card ? formatCard(card) : 'ALL'}`,
  );
  store.persistState(session);
  store.logEvent(session.id, 'CARD_REMOVED_PHYSICAL', { zone, card });

  io.to(room(session.id)).emit('GAME_STATE', {
    eventId: createEventId(),
    timestamp: Date.now(),
    sessionId: session.id,
    type: 'GAME_STATE',
    state: session.engine.getState(),
  });

  return { ok: true, zone, state: session.engine.getState() };
}
