import fs from 'node:fs';
import path from 'node:path';
import {
  createEventId,
  DEFAULT_RULES,
  type CreateSessionRequest,
  type GameState,
  type SessionConfig,
} from '@bk/shared';
import { BlackjackEngine } from '@bk/engine';

export interface LiveSession {
  id: string;
  config: SessionConfig;
  engine: BlackjackEngine;
  cameraConnected: boolean;
  cameraFps?: number;
  cameraLatencyMs?: number;
  createdAt: number;
  recentEventIds: Set<string>;
  markerCooldown: Map<string, number>;
}

function generateSessionId(): string {
  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  let id = '';
  for (let i = 0; i < 6; i++) {
    id += alphabet[Math.floor(Math.random() * alphabet.length)];
  }
  return id;
}

/**
 * In-memory sessions + JSON file persistence (Render Free disk ephemeral OK).
 * Avoids native SQLite bindings for portable Windows/Linux installs.
 */
export class SessionStore {
  private sessions = new Map<string, LiveSession>();
  private dataDir: string;
  private logPath: string;

  constructor(dataDir = process.env.DATA_DIR || './data') {
    this.dataDir = dataDir;
    this.logPath = path.join(dataDir, 'events.jsonl');
    fs.mkdirSync(dataDir, { recursive: true });
  }

  create(req: CreateSessionRequest): LiveSession {
    let id = generateSessionId();
    while (this.sessions.has(id)) id = generateSessionId();

    const config: SessionConfig = {
      sessionId: id,
      playerCount: req.playerCount,
      players: req.players.slice(0, req.playerCount),
      rules: { ...DEFAULT_RULES, ...req.rules },
    };

    const engine = new BlackjackEngine(config);
    const session: LiveSession = {
      id,
      config,
      engine,
      cameraConnected: false,
      createdAt: Date.now(),
      recentEventIds: new Set(),
      markerCooldown: new Map(),
    };
    this.sessions.set(id, session);
    this.persistState(session);
    return session;
  }

  get(id: string): LiveSession | undefined {
    return this.sessions.get(id.toUpperCase());
  }

  persistState(session: LiveSession): void {
    const file = path.join(this.dataDir, `session_${session.id}.json`);
    fs.writeFileSync(
      file,
      JSON.stringify(
        {
          config: session.config,
          state: session.engine.getState(),
          createdAt: session.createdAt,
        },
        null,
        2,
      ),
    );
  }

  logEvent(sessionId: string, type: string, payload: unknown): void {
    const line = JSON.stringify({
      id: createEventId(),
      sessionId,
      ts: Date.now(),
      type,
      payload,
    });
    fs.appendFileSync(this.logPath, line + '\n');
  }

  seenEvent(session: LiveSession, eventId: string): boolean {
    if (session.recentEventIds.has(eventId)) return true;
    session.recentEventIds.add(eventId);
    if (session.recentEventIds.size > 500) {
      const first = session.recentEventIds.values().next().value;
      if (first) session.recentEventIds.delete(first);
    }
    return false;
  }

  markerOnCooldown(session: LiveSession, key: string, ms = 2500): boolean {
    const last = session.markerCooldown.get(key) ?? 0;
    if (Date.now() - last < ms) return true;
    session.markerCooldown.set(key, Date.now());
    return false;
  }

  getState(session: LiveSession): GameState {
    return session.engine.getState();
  }
}
