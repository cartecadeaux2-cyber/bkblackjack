import { useState } from 'react';
import { Link } from 'react-router-dom';
import { DEFAULT_RULES, type TableRules } from '@bk/shared';

const STORAGE_KEY = 'bk_rules';

export function loadSavedRules(): TableRules {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_RULES };
    return { ...DEFAULT_RULES, ...JSON.parse(raw) };
  } catch {
    return { ...DEFAULT_RULES };
  }
}

export function SettingsPage() {
  const [rules, setRules] = useState<TableRules>(() => loadSavedRules());
  const [saved, setSaved] = useState(false);

  function update<K extends keyof TableRules>(key: K, value: TableRules[K]) {
    setRules((r) => ({ ...r, [key]: value }));
    setSaved(false);
  }

  function save() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(rules));
    setSaved(true);
  }

  return (
    <div className="app-shell">
      <nav className="nav-links">
        <Link to="/">Croupier</Link>
        <Link to="/settings">Réglages</Link>
        <Link to="/simulate">Simulation</Link>
      </nav>
      <h1 className="brand">Settings</h1>
      <p className="sub">Règles de table configurables — jamais hardcodées dans le moteur UI</p>

      <div className="panel" style={{ maxWidth: 640 }}>
        <div className="field">
          <label>Nombre de jeux (decks)</label>
          <input
            type="number"
            min={1}
            max={8}
            value={rules.deckCount}
            onChange={(e) => update('deckCount', Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Paiement blackjack</label>
          <select
            value={rules.blackjackPayout}
            onChange={(e) => update('blackjackPayout', e.target.value as TableRules['blackjackPayout'])}
          >
            <option value="3:2">3:2</option>
            <option value="6:5">6:5</option>
          </select>
        </div>
        <div className="field">
          <label>Dealer soft 17</label>
          <select
            value={rules.dealerSoft17Rule}
            onChange={(e) => update('dealerSoft17Rule', e.target.value as 'HIT' | 'STAND')}
          >
            <option value="STAND">STAND</option>
            <option value="HIT">HIT</option>
          </select>
        </div>
        <div className="field">
          <label>Règle du double</label>
          <select
            value={rules.doubleRule}
            onChange={(e) => update('doubleRule', e.target.value as TableRules['doubleRule'])}
          >
            <option value="any_two_cards">Any two cards</option>
            <option value="9_to_11">9–11</option>
            <option value="10_to_11">10–11</option>
            <option value="11_only">11 only</option>
          </select>
        </div>
        <div className="field">
          <label>Double after split</label>
          <select
            value={String(rules.doubleAfterSplit)}
            onChange={(e) => update('doubleAfterSplit', e.target.value === 'true')}
          >
            <option value="true">Oui</option>
            <option value="false">Non</option>
          </select>
        </div>
        <div className="field">
          <label>Split autorisé</label>
          <select
            value={String(rules.splitAllowed)}
            onChange={(e) => update('splitAllowed', e.target.value === 'true')}
          >
            <option value="true">Oui</option>
            <option value="false">Non</option>
          </select>
        </div>
        <div className="field">
          <label>Max splits</label>
          <input
            type="number"
            min={1}
            max={4}
            value={rules.maxSplits}
            onChange={(e) => update('maxSplits', Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Resplit</label>
          <select
            value={String(rules.resplitAllowed)}
            onChange={(e) => update('resplitAllowed', e.target.value === 'true')}
          >
            <option value="true">Oui</option>
            <option value="false">Non</option>
          </select>
        </div>
        <div className="field">
          <label>Split des As</label>
          <select
            value={String(rules.splitAces)}
            onChange={(e) => update('splitAces', e.target.value === 'true')}
          >
            <option value="true">Oui</option>
            <option value="false">Non</option>
          </select>
        </div>
        <div className="field">
          <label>Cartes après split As</label>
          <input
            type="number"
            min={1}
            max={2}
            value={rules.cardsAfterSplitAces}
            onChange={(e) => update('cardsAfterSplitAces', Number(e.target.value))}
          />
        </div>
        <div className="field">
          <label>Surrender</label>
          <select
            value={String(rules.surrenderAllowed)}
            onChange={(e) => update('surrenderAllowed', e.target.value === 'true')}
          >
            <option value="false">Non</option>
            <option value="true">Oui</option>
          </select>
        </div>
        <div className="field">
          <label>Hole card</label>
          <select
            value={rules.holeCardMode}
            onChange={(e) => update('holeCardMode', e.target.value as TableRules['holeCardMode'])}
          >
            <option value="hole_card">Hole card</option>
            <option value="no_hole_card">No hole card</option>
          </select>
        </div>

        <button className="btn btn-primary" onClick={save}>
          Enregistrer localement
        </button>
        {saved && <p style={{ color: 'var(--ok)' }}>Règles sauvegardées (appliquées à la prochaine création de session).</p>}
      </div>
    </div>
  );
}
