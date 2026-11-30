import { useState } from 'react';
import { Link } from 'react-router-dom';
import { BlackjackEngine } from '@bk/engine';
import { DEFAULT_RULES, type GameState, type ZoneId } from '@bk/shared';
import { cardLabel, isRedSuit } from '../lib/format';

/** Offline engine playground — no camera required. */
export function SimulatePage() {
  const [engine] = useState(
    () =>
      new BlackjackEngine({
        sessionId: 'SIM',
        playerCount: 2,
        players: [
          { seat: 1, name: 'Thomas' },
          { seat: 2, name: 'Lucas' },
        ],
        rules: DEFAULT_RULES,
      }),
  );
  const [state, setState] = useState<GameState>(() => engine.getState());

  function refresh() {
    setState(engine.getState());
  }

  function dealDemo() {
    engine.simulateDeal([
      { zone: 'PLAYER_1', card: { rank: '8', suit: 'SPADES' } },
      { zone: 'PLAYER_2', card: { rank: 'Q', suit: 'HEARTS' } },
      { zone: 'DEALER', card: { rank: 'K', suit: 'CLUBS' } },
      { zone: 'PLAYER_1', card: { rank: '10', suit: 'SPADES' } },
      { zone: 'PLAYER_2', card: { rank: 'Q', suit: 'CLUBS' } },
      { zone: 'DEALER', card: { hidden: true } },
    ]);
    refresh();
  }

  return (
    <div className="app-shell">
      <nav className="nav-links">
        <Link to="/">Croupier</Link>
        <Link to="/settings">Réglages</Link>
        <Link to="/simulate">Simulation</Link>
      </nav>
      <h1 className="brand">Simulation</h1>
      <p className="sub">Moteur Blackjack sans caméra — validation des règles</p>

      <div className="panel">
        <p>{state.message}</p>
        <p style={{ color: 'var(--muted)' }}>Phase: {state.phase}</p>
        <div className="actions" style={{ justifyContent: 'flex-start' }}>
          <button className="btn btn-primary" onClick={dealDemo}>
            Deal démo 2 joueurs
          </button>
          <button className="btn btn-hit" onClick={() => { engine.applyPlayerAction('HIT'); refresh(); }}>
            HIT
          </button>
          <button className="btn btn-stand" onClick={() => { engine.applyPlayerAction('STAND'); refresh(); }}>
            STAND
          </button>
          <button className="btn" onClick={() => { engine.applyPlayerAction('DOUBLE'); refresh(); }}>
            DOUBLE
          </button>
          <button className="btn" onClick={() => { engine.applyPlayerAction('SPLIT'); refresh(); }}>
            SPLIT
          </button>
          <button
            className="btn"
            onClick={() => {
              const zone = (state.players.find((p) => p.seat === state.activeSeat)?.zone ??
                'PLAYER_1') as ZoneId;
              engine.receiveCard(zone, { rank: '5', suit: 'DIAMONDS' });
              refresh();
            }}
          >
            +5♦ zone active
          </button>
          <button
            className="btn"
            onClick={() => {
              engine.revealHoleCard({ rank: '6', suit: 'DIAMONDS' });
              refresh();
            }}
          >
            Reveal hole 6♦
          </button>
          <button className="btn" onClick={() => { engine.nextRound(); refresh(); }}>
            Next round
          </button>
        </div>
      </div>

      <div className="panel" style={{ marginTop: '1rem' }}>
        {state.players.map((p) =>
          p.hands.map((h) => (
            <div key={h.id} className="player-row">
              <div>
                <p className="player-name">{p.name}</p>
                <div className="cards-line">
                  {h.cards.map((c, i) => (
                    <span key={i} className={`mini-card ${isRedSuit(c) ? 'red' : ''}`}>
                      {cardLabel(c)}
                    </span>
                  ))}
                </div>
              </div>
              <div className="total">{h.total.best}</div>
              <div>
                {h.status} {h.result}
              </div>
            </div>
          )),
        )}
        <div className="player-row">
          <div>
            <p className="player-name">BANQUE</p>
            <div className="cards-line">
              {state.dealer.cards.map((c, i) => (
                <span key={i} className={`mini-card ${isRedSuit(c) ? 'red' : ''}`}>
                  {cardLabel(c)}
                </span>
              ))}
            </div>
          </div>
          <div className="total">{state.dealer.total.best}</div>
          <div>{state.dealer.status}</div>
        </div>
      </div>

      <div className="panel log" style={{ marginTop: '1rem' }}>
        {[...state.eventLog].reverse().map((e) => (
          <div key={e.id}>
            {e.message}
          </div>
        ))}
      </div>
    </div>
  );
}
