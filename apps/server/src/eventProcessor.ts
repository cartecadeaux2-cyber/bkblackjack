import type {
  CardDetectedPayload,
  MarkerDetectedPayload,
  PlayerAction,
  PlayingCard,
  ZoneId,
} from '@bk/shared';
import type { LiveSession, SessionStore } from './sessionStore.js';

export class EventProcessor {
  constructor(private store: SessionStore) {}

  handleCard(session: LiveSession, payload: CardDetectedPayload) {
    if (payload.status === 'MOVING' || payload.status === 'CANDIDATE') {
      return { ignored: true as const, reason: 'Not confirmed yet' };
    }

    if (payload.status === 'NEEDS_CONFIRMATION') {
      return { needsConfirmation: true as const, payload };
    }

    const zone = payload.zone;
    if (payload.status === 'HIDDEN') {
      const result = session.engine.receiveCard(zone, { hidden: true });
      this.store.persistState(session);
      this.store.logEvent(session.id, 'CARD_HIDDEN', payload);
      return result;
    }

    if (!payload.rank || !payload.suit) {
      return { needsConfirmation: true as const, payload };
    }

    const card: PlayingCard = { rank: payload.rank, suit: payload.suit };
    const result = session.engine.receiveCard(zone, card);
    this.store.persistState(session);
    this.store.logEvent(session.id, 'CARD_CONFIRMED', payload);
    return result;
  }

  handleMarker(session: LiveSession, payload: MarkerDetectedPayload) {
    const key = `${payload.zone}:${payload.action}`;
    if (this.store.markerOnCooldown(session, key)) {
      return { ok: false as const, ignored: true as const, reason: 'Marker cooldown' };
    }

    const seat = zoneToSeat(payload.zone);
    if (!seat) {
      return { ok: false as const, ignored: true as const, reason: 'Marker not in player zone' };
    }

    const action: PlayerAction = payload.action;
    const result = session.engine.applyPlayerAction(action, seat);
    this.store.persistState(session);
    this.store.logEvent(session.id, 'MARKER_ACTION', payload);
    return result;
  }
}

function zoneToSeat(zone: ZoneId): number | null {
  if (zone === 'PLAYER_1') return 1;
  if (zone === 'PLAYER_2') return 2;
  if (zone === 'PLAYER_3') return 3;
  return null;
}
