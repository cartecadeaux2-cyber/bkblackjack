import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { QRCodeSVG } from 'qrcode.react';
import type { PlayerAction } from '@bk/shared';
import { CONFIG } from '../config';
import { useSessionSocket } from '../hooks/useSessionSocket';
import { cardLabel, isRedSuit } from '../lib/format';
import { loadSavedRules } from './SettingsPage';

export function DealerPage() {
  const [playerCount, setPlayerCount] = useState<1 | 2 | 3>(3);
  const [names, setNames] = useState(['Thomas', 'Lucas', 'Sarah']);
  const [sessionId, setSessionId] = useState<string | null>(
    () => localStorage.getItem('bk_session') || null,
  );
  const [creating, setCreating] = useState(false);

  const { connected, state, cameraStatus, lastError, lastPipeline, clearError, emitDealer } =
    useSessionSocket(sessionId, 'DEALER');

  // Always use current origin so QR never points to an old Netlify URL.
  const cameraLink = useMemo(() => {
    if (!sessionId) return '';
    return `${window.location.origin}/camera/${sessionId}`;
  }, [sessionId]);

  async function createSession() {
    setCreating(true);
    try {
      const players = Array.from({ length: playerCount }, (_, i) => ({
        seat: (i + 1) as 1 | 2 | 3,
        name: names[i] || `Joueur ${i + 1}`,
      }));
      const res = await fetch(`${CONFIG.apiUrl}/api/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          playerCount,
          players,
          rules: loadSavedRules(),
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setSessionId(data.sessionId);
      localStorage.setItem('bk_session', data.sessionId);
      localStorage.removeItem('bk_camera_url');
    } catch (e) {
      alert(`Création session échouée: ${e}`);
    } finally {
      setCreating(false);
    }
  }

  function action(a: PlayerAction) {
    emitDealer('PLAYER_ACTION', { action: a });
  }

  return (
    <div className="app-shell">
      <nav className="nav-links">
        <Link to="/">Croupier</Link>
        <Link to="/settings">Réglages</Link>
        <Link to="/simulate">Simulation</Link>
        {sessionId && <Link to={`/camera/${sessionId}`}>Ouvrir caméra</Link>}
      </nav>

      <h1 className="brand">BK Blackjack Live</h1>
      <p className="sub">Blackjack physique assisté caméra — synchronisation temps réel</p>

      {!sessionId && (
        <div className="panel" style={{ maxWidth: 520 }}>
          <div className="field">
            <label>Nombre de joueurs</label>
            <select
              value={playerCount}
              onChange={(e) => setPlayerCount(Number(e.target.value) as 1 | 2 | 3)}
            >
              <option value={1}>1</option>
              <option value={2}>2</option>
              <option value={3}>3</option>
            </select>
          </div>
          {Array.from({ length: playerCount }, (_, i) => (
            <div className="field" key={i}>
              <label>Joueur {i + 1}</label>
              <input
                value={names[i]}
                onChange={(e) => {
                  const next = [...names];
                  next[i] = e.target.value;
                  setNames(next);
                }}
              />
            </div>
          ))}
          <button className="btn btn-primary" disabled={creating} onClick={createSession}>
            {creating ? 'Création…' : 'Créer la session + QR caméra'}
          </button>
        </div>
      )}

      {sessionId && (
        <div className="grid-2">
          <div>
            <div className="panel" style={{ marginBottom: '1rem' }}>
              <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
                <span className={`status-pill ${connected ? 'ok' : 'bad'}`}>
                  CROUPIER SOCKET {connected ? 'CONNECTED' : 'OFF'}
                </span>
                <span className={`status-pill ${cameraStatus.connected ? 'ok' : 'bad'}`}>
                  Caméra {cameraStatus.connected ? 'CONNECTED' : 'DISCONNECTED'}
                </span>
                {lastPipeline && (
                  <span className="status-pill ok">{lastPipeline}</span>
                )}
                {cameraStatus.fps != null && (
                  <span className="status-pill">FPS {cameraStatus.fps}</span>
                )}
                {cameraStatus.latencyMs != null && (
                  <span className="status-pill">LATENCE {cameraStatus.latencyMs} ms</span>
                )}
                <span className="status-pill">SESSION {sessionId}</span>
              </div>
              <p style={{ color: 'var(--muted)', margin: '0.85rem 0 0' }}>
                {state?.message ?? 'En attente d’état…'}
              </p>
              <p style={{ color: 'var(--gold-dim)', margin: '0.35rem 0 0', fontSize: '0.9rem' }}>
                Phase : {state?.phase ?? '—'} · Manche {state?.roundNumber ?? 0}
              </p>
            </div>

            {state?.phase === 'INITIAL_DEAL' && (
              <div className="turn-banner">
                <h2>DISTRIBUTION</h2>
                <p style={{ margin: '0.35rem 0 0' }}>{state.message}</p>
              </div>
            )}

            {state?.phase === 'DEALER_TURN' && (
              <div className="turn-banner">
                <h2>TOUR DE LA BANQUE</h2>
                <p style={{ margin: '0.35rem 0 0' }}>{state.message}</p>
              </div>
            )}

            {state?.phase === 'PLAYER_TURN' && state.activeSeat && (
              <div className="turn-banner">
                <h2>
                  TOUR DE{' '}
                  {state.players.find((p) => p.seat === state.activeSeat)?.name.toUpperCase()}
                </h2>
                <div className="total">
                  TOTAL :{' '}
                  {state.players
                    .find((p) => p.seat === state.activeSeat)
                    ?.hands.find((h) => h.id === state.activeHandId)?.total.best ?? '—'}
                </div>
                <div className="actions">
                  {state.allowedActions.includes('HIT') && (
                    <button className="btn btn-hit" onClick={() => action('HIT')}>
                      🟢 TIRER
                    </button>
                  )}
                  {state.allowedActions.includes('STAND') && (
                    <button className="btn btn-stand" onClick={() => action('STAND')}>
                      🔴 RESTER
                    </button>
                  )}
                  {state.allowedActions.includes('DOUBLE') && (
                    <button className="btn" onClick={() => action('DOUBLE')}>
                      DOUBLE
                    </button>
                  )}
                  {state.allowedActions.includes('SPLIT') && (
                    <button className="btn" onClick={() => action('SPLIT')}>
                      SPLIT
                    </button>
                  )}
                </div>
              </div>
            )}

            <div className="panel">
              <h3 style={{ marginTop: 0, fontFamily: 'var(--font-display)' }}>Joueurs</h3>
              {state?.players.map((p) => {
                const active = state.activeSeat === p.seat;
                return (
                  <div key={p.id}>
                    {p.hands.map((h, hi) => (
                      <div
                        key={h.id}
                        className={`player-row ${active && h.id === state.activeHandId ? 'active' : ''}`}
                      >
                        <div>
                          <p className="player-name">
                            {p.name}
                            {p.hands.length > 1 ? ` — MAIN ${hi === 0 ? 'A' : 'B'}` : ''}
                          </p>
                          <div className="cards-line">
                            {h.cards.map((c, i) => (
                              <span
                                key={i}
                                className={`mini-card ${isRedSuit(c) ? 'red' : ''}`}
                              >
                                {cardLabel(c)}
                              </span>
                            ))}
                          </div>
                        </div>
                        <div className="total">{h.total.best || '—'}</div>
                        <div>
                          <div>{h.status}</div>
                          {h.result && (
                            <span className={`result-badge ${h.result}`}>{h.result}</span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                );
              })}

              <div className="player-row" style={{ marginTop: '0.5rem' }}>
                <div>
                  <p className="player-name">BANQUE</p>
                  <div className="cards-line">
                    {state?.dealer.cards.map((c, i) => (
                      <span key={i} className={`mini-card ${isRedSuit(c) ? 'red' : ''}`}>
                        {cardLabel(c)}
                      </span>
                    ))}
                  </div>
                </div>
                <div className="total">{state?.dealer.total.best || '—'}</div>
                <div>{state?.dealer.status}</div>
              </div>
            </div>

            <div className="actions" style={{ justifyContent: 'flex-start', marginTop: '1rem' }}>
              <button
                className="btn btn-primary"
                onClick={async () => {
                  if (!sessionId) return;
                  try {
                    const res = await fetch(`${CONFIG.apiUrl}/api/debug/add-card`, {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({
                        sessionId,
                        zone: 'PLAYER_1',
                        card: 'AH',
                        source: 'TEST',
                      }),
                    });
                    const data = await res.json();
                    if (!data.ok) {
                      alert(`TEST CARD échoué: ${data.reason || data.error || res.status}`);
                    }
                  } catch (e) {
                    alert(`TEST CARD erreur: ${e}`);
                  }
                }}
              >
                TEST CARD → CROUPIER (A♥ P1)
              </button>
              <button className="btn" onClick={() => emitDealer('START_ROUND')}>
                Démarrer manche
              </button>
              <button className="btn" onClick={() => emitDealer('NEXT_ROUND')}>
                Nouvelle manche
              </button>
              {state?.phase === 'DEALER_TURN' && (
                <button
                  className="btn"
                  onClick={() => {
                    const rank = prompt('Rang carte cachée (A,2-10,J,Q,K)') as never;
                    const suit = prompt('Couleur (HEARTS,DIAMONDS,CLUBS,SPADES)') as never;
                    if (rank && suit) emitDealer('REVEAL_HOLE', { card: { rank, suit } });
                  }}
                >
                  Révéler hole (manuel)
                </button>
              )}
              <button
                className="btn btn-ghost"
                onClick={() => {
                  localStorage.removeItem('bk_session');
                  localStorage.removeItem('bk_camera_url');
                  setSessionId(null);
                }}
              >
                Quitter session
              </button>
            </div>
          </div>

          <div>
            <div className="panel qr-box">
              <h3 style={{ margin: 0, fontFamily: 'var(--font-display)' }}>Téléphone caméra</h3>
              <p style={{ margin: 0, color: 'var(--muted)', textAlign: 'center', fontSize: '0.9rem' }}>
                Scannez pour ouvrir <code>/camera/{sessionId}</code>
              </p>
              {cameraLink && (
                <QRCodeSVG value={cameraLink} size={200} bgColor="#0d2418" fgColor="#e8f0ea" />
              )}
              <a href={cameraLink} target="_blank" rel="noreferrer">
                {cameraLink}
              </a>
            </div>

            <div className="panel" style={{ marginTop: '1rem' }}>
              <h3 style={{ marginTop: 0, fontFamily: 'var(--font-display)' }}>Journal</h3>
              <div className="log">
                {[...(state?.eventLog ?? [])].reverse().map((e) => (
                  <div key={e.id}>
                    {new Date(e.timestamp).toLocaleTimeString()} — {e.message}
                  </div>
                ))}
              </div>
            </div>

            <div className="panel" style={{ marginTop: '1rem' }}>
              <h3 style={{ marginTop: 0, fontFamily: 'var(--font-display)' }}>Correction manuelle</h3>
              <p style={{ color: 'var(--muted)', fontSize: '0.85rem' }}>
                Ajouter une carte confirmée (si la CV hésite).
              </p>
              <button
                className="btn"
                onClick={() => {
                  const zone = prompt('Zone (PLAYER_1, PLAYER_2, PLAYER_3, DEALER)') as never;
                  const rank = prompt('Rang') as never;
                  const suit = prompt('Suit HEARTS|DIAMONDS|CLUBS|SPADES') as never;
                  if (zone && rank && suit) {
                    emitDealer('MANUAL_ADD_CARD', { zone, card: { rank, suit } });
                  }
                }}
              >
                Ajouter carte
              </button>
            </div>
          </div>
        </div>
      )}

      {lastError && (
        <div className="toast" onClick={clearError} role="button">
          {lastError} — toucher pour fermer
        </div>
      )}
    </div>
  );
}
