import express from 'express';
import cors from 'cors';
import http from 'node:http';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Server } from 'socket.io';
import {
  createEventId,
  type CreateSessionRequest,
  type PlayerAction,
  type PlayingCard,
  type ZoneId,
} from '@bk/shared';
import { SessionStore } from './sessionStore.js';
import { EventProcessor } from './eventProcessor.js';

const PORT = Number(process.env.PORT || 8787);
const FRONTEND_ORIGIN = process.env.FRONTEND_ORIGIN || '*';
const __dirname = path.dirname(fileURLToPath(import.meta.url));

function resolveWebDist(): string | null {
  const candidates = [
    process.env.WEB_DIST,
    path.resolve(process.cwd(), 'apps/web/dist'),
    path.resolve(process.cwd(), '../web/dist'),
    path.resolve(__dirname, '../../../apps/web/dist'),
    path.resolve(__dirname, '../../web/dist'),
  ].filter(Boolean) as string[];

  for (const candidate of candidates) {
    const abs = path.resolve(candidate);
    if (fs.existsSync(path.join(abs, 'index.html'))) return abs;
  }
  return null;
}

const WEB_DIST = resolveWebDist();

const app = express();
app.use(cors({ origin: FRONTEND_ORIGIN === '*' ? true : FRONTEND_ORIGIN.split(',') }));
app.use(express.json({ limit: '1mb' }));

const store = new SessionStore();
const processor = new EventProcessor(store);

/** Prefer request host so QR matches the site the dealer opened (Render). */
function resolvePublicWebUrl(req: express.Request): string {
  const fromEnv = process.env.PUBLIC_WEB_URL?.replace(/\/$/, '');
  const originHeader = req.get('origin')?.replace(/\/$/, '');
  const referer = req.get('referer');
  let fromReferer: string | undefined;
  if (referer) {
    try {
      fromReferer = new URL(referer).origin;
    } catch {
      fromReferer = undefined;
    }
  }
  const proto = (req.get('x-forwarded-proto') || req.protocol || 'https').split(',')[0].trim();
  const host = (req.get('x-forwarded-host') || req.get('host') || '').split(',')[0].trim();
  const fromHost = host ? `${proto}://${host}` : undefined;

  // Prefer same-host as the API when dealer UI is served from Render.
  if (fromHost && !fromHost.includes('localhost')) return fromHost;
  if (originHeader && !originHeader.includes('localhost')) return originHeader;
  if (fromReferer && !fromReferer.includes('localhost')) return fromReferer;
  if (fromEnv) return fromEnv;
  return fromHost || 'http://localhost:5173';
}

app.get('/api/health', (_req, res) => {
  res.json({ ok: true, service: 'bkblackjack', ts: Date.now() });
});

app.post('/api/sessions', (req, res) => {
  const body = req.body as CreateSessionRequest;
  if (!body?.playerCount || !body.players?.length) {
    res.status(400).json({ error: 'playerCount and players required' });
    return;
  }
  const session = store.create(body);
  const publicUrl = resolvePublicWebUrl(req);
  res.json({
    sessionId: session.id,
    config: session.config,
    state: session.engine.getState(),
    cameraUrl: `${publicUrl}/camera/${session.id}`,
  });
});

app.get('/api/sessions/:id', (req, res) => {
  const session = store.get(req.params.id);
  if (!session) {
    res.status(404).json({ error: 'Session not found' });
    return;
  }
  res.json({
    sessionId: session.id,
    config: session.config,
    state: session.engine.getState(),
    cameraConnected: session.cameraConnected,
    cameraFps: session.cameraFps,
    cameraLatencyMs: session.cameraLatencyMs,
  });
});

const server = http.createServer(app);
const io = new Server(server, {
  cors: { origin: FRONTEND_ORIGIN === '*' ? true : FRONTEND_ORIGIN.split(',') },
  transports: ['websocket', 'polling'],
});

function room(sessionId: string) {
  return `session:${sessionId.toUpperCase()}`;
}

function broadcastState(sessionId: string) {
  const session = store.get(sessionId);
  if (!session) return;
  io.to(room(sessionId)).emit('GAME_STATE', {
    eventId: createEventId(),
    timestamp: Date.now(),
    sessionId: session.id,
    type: 'GAME_STATE',
    state: session.engine.getState(),
  });
  io.to(room(sessionId)).emit('CAMERA_STATUS', {
    eventId: createEventId(),
    timestamp: Date.now(),
    sessionId: session.id,
    type: 'CAMERA_STATUS',
    connected: session.cameraConnected,
    fps: session.cameraFps,
    latencyMs: session.cameraLatencyMs,
  });
}

io.on('connection', (socket) => {
  let joinedSession: string | null = null;
  let role: 'DEALER' | 'CAMERA' | null = null;

  socket.on('JOIN', (msg: { sessionId: string; role: 'DEALER' | 'CAMERA' }) => {
    const session = store.get(msg.sessionId);
    if (!session) {
      socket.emit('ERROR', {
        eventId: createEventId(),
        timestamp: Date.now(),
        sessionId: msg.sessionId,
        type: 'ERROR',
        message: 'Session introuvable',
        code: 'SESSION_NOT_FOUND',
      });
      return;
    }
    joinedSession = session.id;
    role = msg.role;
    socket.join(room(session.id));

    if (role === 'CAMERA') {
      session.cameraConnected = true;
      store.logEvent(session.id, 'CAMERA_CONNECTED', { socketId: socket.id });
    }

    socket.emit('GAME_STATE', {
      eventId: createEventId(),
      timestamp: Date.now(),
      sessionId: session.id,
      type: 'GAME_STATE',
      state: session.engine.getState(),
    });
    broadcastState(session.id);
  });

  socket.on('CAMERA_METRICS', (msg: { sessionId: string; fps: number; latencyMs: number }) => {
    const session = store.get(msg.sessionId);
    if (!session) return;
    session.cameraFps = msg.fps;
    session.cameraLatencyMs = msg.latencyMs;
    io.to(room(session.id)).emit('CAMERA_STATUS', {
      eventId: createEventId(),
      timestamp: Date.now(),
      sessionId: session.id,
      type: 'CAMERA_STATUS',
      connected: true,
      fps: msg.fps,
      latencyMs: msg.latencyMs,
    });
  });

  socket.on('CALIBRATION_UPDATED', (msg: { sessionId: string; payload: unknown }) => {
    const session = store.get(msg.sessionId);
    if (!session) return;
    store.logEvent(session.id, 'CALIBRATION_UPDATED', msg.payload);
    io.to(room(session.id)).emit('CALIBRATION_UPDATED', msg);
  });

  socket.on(
    'CARD_UPDATE',
    (msg: {
      eventId: string;
      sessionId: string;
      payload: {
        zone: ZoneId;
        rank?: PlayingCard['rank'];
        suit?: PlayingCard['suit'];
        confidence: number;
        trackingId: string;
        status: string;
      };
    }) => {
      const session = store.get(msg.sessionId);
      if (!session) return;
      if (store.seenEvent(session, msg.eventId)) return;

      const result = processor.handleCard(session, msg.payload as never);
      if ('needsConfirmation' in result && result.needsConfirmation) {
        io.to(room(session.id)).emit('CARD_NEEDS_CONFIRMATION', {
          eventId: createEventId(),
          timestamp: Date.now(),
          sessionId: session.id,
          type: 'CARD_NEEDS_CONFIRMATION',
          payload: msg.payload,
        });
        return;
      }
      if ('ignored' in result && result.ignored && 'reason' in result) {
        socket.emit('EVENT_IGNORED', {
          eventId: createEventId(),
          timestamp: Date.now(),
          sessionId: session.id,
          type: 'EVENT_IGNORED',
          reason: result.reason,
          originalType: 'CARD_UPDATE',
        });
      }
      broadcastState(session.id);
    },
  );

  socket.on(
    'MARKER_ACTION',
    (msg: {
      eventId: string;
      sessionId: string;
      payload: {
        zone: ZoneId;
        color: 'RED' | 'BLUE';
        action: 'STAND' | 'HIT';
        confidence: number;
        trackingId: string;
      };
    }) => {
      const session = store.get(msg.sessionId);
      if (!session) return;
      if (store.seenEvent(session, msg.eventId)) return;
      const result = processor.handleMarker(session, msg.payload);
      if (!result.ok) {
        socket.emit('EVENT_IGNORED', {
          eventId: createEventId(),
          timestamp: Date.now(),
          sessionId: session.id,
          type: 'EVENT_IGNORED',
          reason: 'reason' in result ? result.reason : 'ignored',
          originalType: 'MARKER_ACTION',
        });
      }
      broadcastState(session.id);
    },
  );

  socket.on(
    'DEALER_COMMAND',
    (msg: {
      eventId: string;
      sessionId: string;
      command: string;
      payload?: unknown;
    }) => {
      const session = store.get(msg.sessionId);
      if (!session) return;
      if (store.seenEvent(session, msg.eventId)) return;

      const { command, payload } = msg;
      let result: { ok: boolean; reason?: string } = { ok: true };

      switch (command) {
        case 'START_ROUND':
          result = session.engine.startRound(
            (payload as { bets?: Record<number, number> })?.bets,
          );
          break;
        case 'NEXT_ROUND':
          result = session.engine.nextRound();
          break;
        case 'PLAYER_ACTION': {
          const p = payload as { action: PlayerAction; seat?: number; handId?: string };
          result = session.engine.applyPlayerAction(p.action, p.seat, p.handId);
          break;
        }
        case 'REVEAL_HOLE': {
          const p = payload as { card: PlayingCard };
          result = session.engine.revealHoleCard(p.card);
          break;
        }
        case 'MANUAL_ADD_CARD': {
          const p = payload as { zone: ZoneId; card: PlayingCard | { hidden: true } };
          result = session.engine.receiveCard(p.zone, p.card);
          break;
        }
        case 'CORRECT_CARD': {
          const p = payload as {
            seat?: number;
            dealer?: boolean;
            handId?: string;
            cardIndex: number;
            card: PlayingCard | { hidden: true };
          };
          result = session.engine.correctCard(p, p.card);
          break;
        }
        case 'UPDATE_RULES': {
          result = session.engine.updateRules(payload as never);
          break;
        }
        case 'SIMULATE': {
          const p = payload as {
            sequence: Array<{ zone: ZoneId; card: PlayingCard | { hidden: true } }>;
          };
          result = session.engine.simulateDeal(p.sequence);
          break;
        }
        case 'DEALER_STAND':
          result = session.engine.dealerStand();
          break;
        default:
          result = { ok: false, reason: `Unknown command ${command}` };
      }

      store.persistState(session);
      store.logEvent(session.id, command, payload);
      if (!result.ok) {
        socket.emit('EVENT_IGNORED', {
          eventId: createEventId(),
          timestamp: Date.now(),
          sessionId: session.id,
          type: 'EVENT_IGNORED',
          reason: result.reason ?? 'ignored',
          originalType: command,
        });
      }
      broadcastState(session.id);
    },
  );

  socket.on('disconnect', () => {
    if (joinedSession && role === 'CAMERA') {
      const session = store.get(joinedSession);
      if (session) {
        session.cameraConnected = false;
        store.logEvent(session.id, 'CAMERA_DISCONNECTED', { socketId: socket.id });
        broadcastState(session.id);
      }
    }
  });
});

// Serve SPA when web dist is present (Render all-in-one free deploy).
if (WEB_DIST) {
  app.use(express.static(WEB_DIST, { index: false }));
  app.get('*', (req, res, next) => {
    if (req.path.startsWith('/api') || req.path.startsWith('/socket.io')) {
      next();
      return;
    }
    res.sendFile(path.join(WEB_DIST, 'index.html'));
  });
  console.log(`[bkblackjack] Serving UI from ${WEB_DIST}`);
} else {
  console.warn('[bkblackjack] No web dist found — API only');
}

server.listen(PORT, () => {
  console.log(`[bkblackjack] API + Socket.IO on :${PORT}`);
});
