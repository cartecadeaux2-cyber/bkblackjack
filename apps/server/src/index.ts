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
import { addDetectedCard } from './addDetectedCard.js';
import { removeDetectedCard } from './removeDetectedCard.js';
import { visionService } from './vision/visionService.js';
import type { VisionAnalyzeRequest, VisionZoneKey } from './vision/types.js';
import { letterToSuit } from './vision/types.js';

const PORT = Number(process.env.PORT || 8787);
const FRONTEND_ORIGIN = process.env.FRONTEND_ORIGIN || '*';
const VISION_MODE = (process.env.VISION_MODE || 'DEBUG').toUpperCase();
const __dirname = path.dirname(fileURLToPath(import.meta.url));

await visionService.init();
const visionStatus = visionService.status();
console.log(
  `[bkblackjack] VisionMode=${VISION_MODE} Vision ${visionStatus.vision} provider=${visionStatus.provider} model=${visionStatus.model} status=${visionStatus.modelStatus} geminiKey=${visionStatus.hasGeminiKey}`,
);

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
app.use(express.json({ limit: '6mb' }));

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
  res.json({
    ok: true,
    service: 'bkblackjack',
    ts: Date.now(),
    visionMode: VISION_MODE,
    vision: visionService.status(),
  });
});

function parseCardInput(input: PlayingCard | string): PlayingCard | null {
  if (typeof input !== 'string') {
    if (input?.rank && input?.suit) return input;
    return null;
  }
  const m = input.trim().toUpperCase().match(/^(10|[A2-9JQK])([SHDC♥♦♣♠])$/);
  if (!m) return null;
  const suitLetter =
    m[2] === '♥' ? 'H' : m[2] === '♦' ? 'D' : m[2] === '♣' ? 'C' : m[2] === '♠' ? 'S' : m[2];
  const suit = letterToSuit(suitLetter);
  if (!suit) return null;
  return { rank: m[1] as PlayingCard['rank'], suit };
}

app.get('/api/vision/status', (_req, res) => {
  res.json(visionService.status());
});

app.get('/api/vision/state/:sessionId', (req, res) => {
  res.json(visionService.getSessionState(req.params.sessionId));
});

app.post('/api/vision/reset/:sessionId', (req, res) => {
  visionService.resetSession(req.params.sessionId);
  res.json({ ok: true });
});

/**
 * Local card removal — OpenCV detected ABSENT. Zero Gemini calls.
 */
app.post('/api/vision/clear-zone', (req, res) => {
  try {
    const body = req.body as { sessionId?: string; zone?: VisionZoneKey };
    if (!body?.sessionId || !body?.zone) {
      res.status(400).json({ error: 'sessionId, zone required' });
      return;
    }
    const zone = body.zone;
    if (!['DEALER', 'PLAYER_1', 'PLAYER_2', 'PLAYER_3'].includes(zone)) {
      res.status(400).json({ error: 'invalid zone' });
      return;
    }
    const out = visionService.clearZone(body.sessionId, zone);
    // Zone physically empty → also clear that hand in the blackjack engine
    const cleared = removeDetectedCard(store, io, body.sessionId, zone, null);
    const session = store.get(body.sessionId);
    if (session && out.events.length) {
      for (const ev of out.events) {
        if (ev.type === 'CARD_REMOVED') {
          store.logEvent(session.id, 'VISION_CARD_REMOVED', { ...ev, local: true });
        }
      }
      store.persistState(session);
    }
    const sid = body.sessionId.toUpperCase();
    io.to(room(sid)).emit('VISION_STATE', {
      eventId: createEventId(),
      timestamp: Date.now(),
      type: 'VISION_STATE',
      ...out.state,
      sessionId: sid,
      events: out.events,
      localClear: true,
      engineCleared: cleared.ok,
    });
    res.json({ ...out, engineCleared: cleared.ok });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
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

/**
 * TEST 1 — transport only (no camera, no Gemini).
 * POST { sessionId, zone?: 'PLAYER_1', card?: 'AH' | {rank,suit} }
 */
app.post('/api/debug/add-card', (req, res) => {
  try {
    const body = req.body as {
      sessionId?: string;
      zone?: ZoneId;
      card?: PlayingCard | string;
      source?: 'TEST' | 'GEMINI' | 'VISION' | 'MANUAL';
    };
    if (!body?.sessionId) {
      res.status(400).json({ error: 'sessionId required' });
      return;
    }
    const zone = (body.zone || 'PLAYER_1') as ZoneId;
    const card = parseCardInput(body.card ?? 'AH');
    if (!card) {
      res.status(400).json({ error: 'invalid card — use AH or {rank,suit}' });
      return;
    }
    if (!['DEALER', 'PLAYER_1', 'PLAYER_2', 'PLAYER_3'].includes(zone)) {
      res.status(400).json({ error: 'invalid zone' });
      return;
    }

    console.log(`[1..4] SKIPPED (debug inject) → addDetectedCard`);
    const out = addDetectedCard(
      store,
      io,
      body.sessionId,
      zone,
      card,
      body.source || 'TEST',
    );
    res.status(out.ok ? 200 : 409).json(out);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
});

/**
 * Local (or any) recognizer committed a card — same path as Gemini inject.
 * POST { sessionId, zone, card: { rank, suit } | "QD", confidence?, source? }
 */
/**
 * Physical card instance left the zone (bbox gone) — remove one card from engine.
 * POST { sessionId, zone, card?: { rank, suit } | "QH" }
 */
app.post('/api/vision/card-removed', (req, res) => {
  try {
    const body = req.body as {
      sessionId?: string;
      zone?: ZoneId;
      card?: PlayingCard | string | null;
    };
    if (!body?.sessionId || !body?.zone) {
      res.status(400).json({ error: 'sessionId, zone required' });
      return;
    }
    if (!['DEALER', 'PLAYER_1', 'PLAYER_2', 'PLAYER_3'].includes(body.zone)) {
      res.status(400).json({ error: 'invalid zone' });
      return;
    }
    const card =
      body.card == null || body.card === ''
        ? null
        : parseCardInput(body.card);
    if (body.card != null && body.card !== '' && !card) {
      res.status(400).json({ error: 'invalid card' });
      return;
    }
    const out = removeDetectedCard(
      store,
      io,
      body.sessionId,
      body.zone,
      card,
    );
    res.status(out.ok ? 200 : 409).json(out);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
});

app.post('/api/vision/card-identified', (req, res) => {
  try {
    const body = req.body as {
      sessionId?: string;
      zone?: ZoneId;
      card?: PlayingCard | string;
      confidence?: number;
      source?: 'TEST' | 'GEMINI' | 'VISION' | 'MANUAL';
    };
    if (!body?.sessionId || !body?.zone || body.card == null) {
      res.status(400).json({ error: 'sessionId, zone, card required' });
      return;
    }
    const card = parseCardInput(body.card);
    if (!card) {
      res.status(400).json({ error: 'invalid card' });
      return;
    }
    if (!['DEALER', 'PLAYER_1', 'PLAYER_2', 'PLAYER_3'].includes(body.zone)) {
      res.status(400).json({ error: 'invalid zone' });
      return;
    }
    console.log(
      `[CARD_IDENTIFIED] ${body.zone} ${card.rank}${card.suit} conf=${body.confidence ?? '?'} src=${body.source || 'VISION'}`,
    );
    const out = addDetectedCard(
      store,
      io,
      body.sessionId,
      body.zone,
      card,
      body.source || 'VISION',
    );
    res.status(out.ok ? 200 : 409).json(out);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    res.status(500).json({ error: message });
  }
});

/**
 * Analyze one zone crop with Vision AI (Gemini/OpenAI).
 * Client must only call when local change detection fires — not every frame.
 */
app.post('/api/vision/analyze', async (req, res) => {
  try {
    const body = req.body as VisionAnalyzeRequest;
    if (!body?.sessionId || !body?.zone || !body?.imageBase64) {
      res.status(400).json({ error: 'sessionId, zone, imageBase64 required' });
      return;
    }
    const zone = body.zone as VisionZoneKey;
    if (!['DEALER', 'PLAYER_1', 'PLAYER_2', 'PLAYER_3'].includes(zone)) {
      res.status(400).json({ error: 'invalid zone' });
      return;
    }

    const out = await visionService.analyze({
      sessionId: body.sessionId,
      zone,
      imageBase64: body.imageBase64,
      mimeType: body.mimeType || 'image/jpeg',
    });

    const injectResults = [];
    for (const ev of out.events) {
      if (ev.type === 'CARD_ADDED') {
        console.log(`[4] CARD_IDENTIFIED ${ev.zone} ${ev.card.code}`);
        const injected = addDetectedCard(
          store,
          io,
          body.sessionId,
          ev.zone,
          { rank: ev.card.rank, suit: ev.card.suit },
          'GEMINI',
        );
        injectResults.push(injected);
      } else if (ev.type === 'CARD_REMOVED') {
        store.logEvent(body.sessionId, 'VISION_CARD_REMOVED', ev);
      }
    }

    const sid = body.sessionId.toUpperCase();
    io.to(room(sid)).emit('VISION_STATE', {
      eventId: createEventId(),
      timestamp: Date.now(),
      type: 'VISION_STATE',
      ...out.state,
      sessionId: sid,
      lastResult: out.result,
      events: out.events,
      skipped: out.skipped,
      reason: out.reason,
      injectResults,
    });

    res.json({ ...out, injectResults });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error('[vision/analyze]', message);
    const quota = /QUOTA_EXCEEDED|HTTP 429/i.test(message);
    res.status(quota ? 429 : 502).json({
      error: message,
      quotaExceeded: quota,
    });
  }
});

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

      const payload = msg.payload;
      if (payload.status === 'MOVING' || payload.status === 'CANDIDATE') {
        return;
      }
      // Face-down hole card: presence only — no rank required (must run before rank check)
      if (payload.status === 'HIDDEN') {
        const result = processor.handleCard(session, payload as never);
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
        return;
      }
      if (payload.status === 'NEEDS_CONFIRMATION' || !payload.rank || !payload.suit) {
        io.to(room(session.id)).emit('CARD_NEEDS_CONFIRMATION', {
          eventId: createEventId(),
          timestamp: Date.now(),
          sessionId: session.id,
          type: 'CARD_NEEDS_CONFIRMATION',
          payload,
        });
        return;
      }
      addDetectedCard(
        store,
        io,
        session.id,
        payload.zone,
        { rank: payload.rank, suit: payload.suit },
        'VISION',
      );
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
          if ('hidden' in p.card && p.card.hidden) {
            result = session.engine.receiveCard(p.zone, p.card);
          } else {
            const injected = addDetectedCard(
              store,
              io,
              session.id,
              p.zone,
              p.card as PlayingCard,
              'MANUAL',
            );
            result = injected.ok
              ? { ok: true }
              : { ok: false, reason: injected.reason };
            // addDetectedCard already broadcast — skip duplicate below
            if (injected.ok) {
              store.logEvent(session.id, command, payload);
              return;
            }
          }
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
