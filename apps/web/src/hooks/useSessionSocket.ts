import { useCallback, useEffect, useRef, useState } from 'react';
import { io, Socket } from 'socket.io-client';
import type { GameState } from '@bk/shared';
import { createEventId } from '@bk/shared';
import { CONFIG } from '../config';

export function useSessionSocket(sessionId: string | null, role: 'DEALER' | 'CAMERA') {
  const socketRef = useRef<Socket | null>(null);
  const [connected, setConnected] = useState(false);
  const [state, setState] = useState<GameState | null>(null);
  const [cameraStatus, setCameraStatus] = useState<{
    connected: boolean;
    fps?: number;
    latencyMs?: number;
  }>({ connected: false });
  const [lastError, setLastError] = useState<string | null>(null);
  const [needsCardConfirm, setNeedsCardConfirm] = useState<unknown>(null);
  const [lastPipeline, setLastPipeline] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;

    const socket = io(CONFIG.wsUrl, {
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionAttempts: Infinity,
      reconnectionDelay: 800,
    });
    socketRef.current = socket;

    socket.on('connect', () => {
      setConnected(true);
      socket.emit('JOIN', { sessionId, role });
      console.log('[10] CROUPIER SOCKET CONNECTED', sessionId, role);
    });
    socket.on('disconnect', () => setConnected(false));
    socket.on('GAME_STATE', (msg: { state: GameState }) => {
      console.log('[10] CROUPIER_RECEIVED GAME_STATE', {
        phase: msg.state?.phase,
        p1: msg.state?.players?.[0]?.hands?.[0]?.cards,
      });
      setState(msg.state);
      console.log('[11] CROUPIER_RENDERED');
    });
    socket.on('CAMERA_STATUS', (msg: { connected: boolean; fps?: number; latencyMs?: number }) =>
      setCameraStatus({ connected: msg.connected, fps: msg.fps, latencyMs: msg.latencyMs }),
    );
    socket.on('ERROR', (msg: { message: string }) => setLastError(msg.message));
    socket.on('EVENT_IGNORED', (msg: { reason: string }) => {
      console.warn('[CROUPIER] EVENT_IGNORED', msg.reason);
      setLastError(msg.reason);
    });
    socket.on('CARD_NEEDS_CONFIRMATION', (msg: unknown) => setNeedsCardConfirm(msg));
    socket.on(
      'CARD_PIPELINE',
      (msg: { zone?: string; card?: { rank: string; suit: string }; source?: string }) => {
        const line = `EVENT RECEIVED ${msg.source ?? ''} ${msg.zone ?? ''} ${msg.card?.rank ?? ''}${msg.card?.suit ?? ''}`;
        console.log('[10]', line, msg);
        setLastPipeline(line);
      },
    );

    return () => {
      socket.disconnect();
      socketRef.current = null;
    };
  }, [sessionId, role]);

  const emitDealer = useCallback(
    (command: string, payload?: unknown) => {
      if (!sessionId || !socketRef.current) return;
      socketRef.current.emit('DEALER_COMMAND', {
        eventId: createEventId(),
        sessionId,
        command,
        payload,
      });
    },
    [sessionId],
  );

  const emitCard = useCallback(
    (payload: unknown) => {
      if (!sessionId || !socketRef.current) return;
      socketRef.current.emit('CARD_UPDATE', {
        eventId: createEventId(),
        timestamp: Date.now(),
        sessionId,
        payload,
      });
    },
    [sessionId],
  );

  const emitMarker = useCallback(
    (payload: unknown) => {
      if (!sessionId || !socketRef.current) return;
      socketRef.current.emit('MARKER_ACTION', {
        eventId: createEventId(),
        timestamp: Date.now(),
        sessionId,
        payload,
      });
    },
    [sessionId],
  );

  const emitMetrics = useCallback(
    (fps: number, latencyMs: number) => {
      if (!sessionId || !socketRef.current) return;
      socketRef.current.emit('CAMERA_METRICS', { sessionId, fps, latencyMs });
    },
    [sessionId],
  );

  const emitCalibration = useCallback(
    (payload: unknown) => {
      if (!sessionId || !socketRef.current) return;
      socketRef.current.emit('CALIBRATION_UPDATED', { sessionId, payload });
    },
    [sessionId],
  );

  return {
    connected,
    state,
    cameraStatus,
    lastError,
    lastPipeline,
    needsCardConfirm,
    clearError: () => setLastError(null),
    clearConfirm: () => setNeedsCardConfirm(null),
    emitDealer,
    emitCard,
    emitMarker,
    emitMetrics,
    emitCalibration,
    setState,
  };
}
