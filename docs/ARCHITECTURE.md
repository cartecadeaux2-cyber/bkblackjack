# BK Blackjack Live — Plan Technique

## Vision produit

Application web de Blackjack **physique** assisté par caméra :
- **Appareil maître** (croupier) : UI premium, état de partie, contrôles, corrections
- **Appareil caméra** (2e téléphone) : capture + Computer Vision locale + événements structurés
- **Serveur temps réel** : sessions, sync, autorité du moteur de règles

Priorités : **fiabilité > cohérence moteur > latence > reconnaissance > UX > esthétique**.

---

## Stack retenue

| Couche | Technologie | Pourquoi |
|--------|-------------|---------|
| Frontend | Vite + React 18 + TypeScript | Netlify gratuit, HMR, tree-shaking |
| Routing | React Router | `/`, `/camera/:sessionId`, `/settings`, `/simulate` |
| Serveur | Node.js + Express + Socket.IO | Render Free, WebSocket fiable |
| Persistance | better-sqlite3 | Sessions / logs sur Render Free |
| CV | OpenCV.js (WASM) | Contours, perspective, ROI, markers HSV |
| Classif. cartes | Pipeline multi-étapes (detect → rectify → classify) | Pas de LLM vision ; templates + features |
| Build | npm workspaces | Partage types/engine entre web & server |
| Deploy | Netlify (front) + Render Free (API) | Hébergement 100% gratuit (Frenchblock) |

### Pourquoi pas WebRTC vidéo permanente ?

Le téléphone caméra **traite localement** et n’envoie **que des événements JSON** (`CARD_DETECTED`, `MARKER_HIT`, …).  
WebRTC reste optionnel uniquement pour un **preview debug** ponctuel, jamais pour le pipeline de jeu.

### Pourquoi OpenCV.js + classifieur dédié (pas un LLM) ?

Un LLM multimodal dans le navigateur mobile est trop lent, trop cher, et non déterministe.  
Architecture CV classique :

```
Frame → Homography (calibration)
     → ROI crop (P1/P2/P3/DEALER/BET)
     → Card Detector (contours / aspect ratio)
     → Tracker (IoU + association temporelle)
     → Rectifier (warp perspective carte)
     → Rank/Suit Classifier (template/features sur coins)
     → Anti-flapping (candidate → confirmed)
     → EventEmitter → Socket.IO
```

**Fallback** si confiance faible : statut `NEEDS_CONFIRMATION` → le croupier corrige manuellement. Jamais d’invention de rang.

### Limitation navigateur mobile (transparence)

Sur certains téléphones, OpenCV.js + 720p peut saturer le CPU. Mitigations :
1. Résolution de travail 640×480 (preview HD optionnel)
2. Traitement ROI uniquement (pas toute l’image)
3. Skip frames si backlog (`requestAnimationFrame` + budget ms)
4. Classifieur sur crop rectifié ~120×180 px
5. Si WASM trop lent : mode hybride « crop → serveur léger » (dernier recours, documenté)

---

## Architecture logique

```
┌─────────────────┐     events JSON      ┌──────────────────┐
│  CAMERA PHONE   │ ───────────────────► │  RENDER SERVER   │
│  /camera/:id    │ ◄─── state sync ──── │  Socket.IO       │
│  vision/*       │                      │  BlackjackEngine │
└─────────────────┘                      │  SessionStore    │
                                         └────────┬─────────┘
┌─────────────────┐     actions UI                │
│  DEALER DEVICE  │ ◄─────────────────────────────┘
│  /              │
│  ui/*           │
└─────────────────┘
```

**Autorité** : le serveur (BlackjackEngine) refuse toute action illégale.  
La caméra **ne décide jamais** des règles ; elle émet des observations.

### Flux données

```
CameraDetection → EventProcessor → GameState → BlackjackEngine → UI broadcast
```

---

## Structure des packages

```
bkblackjack/
├── apps/
│   ├── web/                 # Netlify — UI croupier + caméra
│   └── server/              # Render — API + Socket.IO + SQLite
├── packages/
│   ├── shared/              # Types, events, protocol
│   ├── engine/              # BlackjackEngine + state machine
│   └── vision/              # Calibration, detection, tracking, markers
├── docs/
│   └── ARCHITECTURE.md
└── netlify.toml
```

Mapping demandé ↔ packages :
- `/camera` → `apps/web` route + `packages/vision`
- `/detection` `/tracking` `/calibration` → `packages/vision`
- `/blackjack` `/game-state` → `packages/engine`
- `/events` → `packages/shared` + server EventProcessor
- `/server` → `apps/server`
- `/ui` `/settings` → `apps/web`
- `/tests` → Vitest dans `packages/engine` (+ e2e)

---

## State machine

```
WAITING → BETTING → INITIAL_DEAL
  → PLAYER_N_TURN (N = 1..players, + mains split)
  → DEALER_TURN → RESULT → NEW_ROUND
```

États main : `ACTIVE | STANDING | BUST | BLACKJACK | DOUBLED | WAITING_CARD | SPLIT_PENDING`

---

## Tracking & anti-flapping

Objet carte persistant :

```ts
{
  id: "card_17",
  zone: "PLAYER_1",
  rank: "8",
  suit: "SPADES",
  confidence: 0.98,
  status: "MOVING" | "CANDIDATE" | "CONFIRMED" | "HIDDEN" | "NEEDS_CONFIRMATION",
  trackingId: "...",
  lastKnownCard: {...},
  candidateCard: {...}
}
```

Règles :
- Apparition → `MOVING` tant que centroid bouge
- Stabilité N frames → `CANDIDATE`
- K observations cohérentes (rank+suit) au-dessus du seuil → `CONFIRMED`
- Hésitation → ne pas muter l’état officiel
- Face cachée → `HIDDEN` (pas de rang inventé)
- Markers rouge/bleu : cooldown + one-shot event après confirmation

---

## Protocole temps réel (événements)

Chaque event : `{ eventId, timestamp, type, zone?, confidence?, payload }`

Types principaux :
- `SESSION_JOIN` / `CAMERA_CONNECTED` / `CAMERA_DISCONNECTED`
- `CALIBRATION_UPDATED`
- `CARD_APPEARED` / `CARD_CONFIRMED` / `CARD_REMOVED` / `CARD_HIDDEN`
- `MARKER_HIT` / `MARKER_STAND` (dédupliqués)
- `DEALER_ACTION` (HIT/STAND/DOUBLE/SPLIT/CORRECT/REVEAL)
- `GAME_STATE` (snapshot broadcast)

Déduplication : `eventId` + fenêtre cooldown + validation contre state machine.

---

## Calibration tapis

1. Détection contour global (4 coins A4 assemblés)
2. Homographie → plan virtuel normalisé
3. Détection zones colorées / contours labellisés : BANQUE, P1–P3, MISES
4. Stockage ROI en coordonnées virtuelles (indépendant du téléphone)
5. Recalibration manuelle si caméra déplacée

Les cartes sont cherchées **uniquement dans les ROI** (pas full-frame prioritaire).

---

## Règles configurables (Settings)

- `deckCount`, `blackjackPayout` (3:2 / 6:5)
- `dealerSoft17Rule`: `HIT` | `STAND`
- `doubleRule`: `any_two_cards` | `9_to_11` | `10_to_11` | `11_only`
- `doubleAfterSplit`, `splitAllowed`, `maxSplits`, `resplit`, `splitAces`, `cardsAfterSplitAces`
- `surrender`, `holeCard` / `noHoleCard`
- `playerCount` 1–3 + noms

---

## Déploiement

### Netlify (`apps/web`)
- Build : `npm run build -w @bk/web`
- Publish : `apps/web/dist`
- Redirects SPA
- Env : `VITE_API_URL`, `VITE_WS_URL` → Render

### Render Free (`apps/server`)
- `npm start -w @bk/server`
- Health : `GET /api/health` (UptimeRobot 5 min)
- CORS : origine Netlify
- SQLite fichier ephemeral (sessions volatiles OK pour MVP ; regen via reconnect)

### Flux QR
`https://<site>.netlify.app/camera/ABC123` → rôle CAMERA de la session `ABC123`

---

## Phases d’implémentation

| Phase | Livrable | Critère de sortie |
|-------|----------|-------------------|
| 0 | Ce document + décisions | Validé |
| 1 | Scaffold monorepo + health | `npm test` / build OK |
| 2 | BlackjackEngine | API complète règles |
| 3 | Tests moteur | 100% scénarios listés |
| 4–5 | Calibration + ROI | Homography + zones |
| 6–8 | Detect / track / classify | Vraies cartes, pas mock |
| 9 | Markers R/B | One-shot HIT/STAND |
| 10 | UI caméra | Connect + calibrate + FPS |
| 11 | Socket sync | Reconnect auto |
| 12 | UI croupier | Dashboard premium |
| 13 | Wiring engine ↔ events | Actions refusées si illégales |
| 14 | Simulation + e2e | Mode sans caméra |
| 15 | Perf ROI / budget frame | Latence événement < ~100ms cible |
| 16 | Deploy Netlify + Render | Checklist §49 |

---

## Mode simulation

Sans caméra : injecter des événements carte/action pour valider le moteur et l’UI (HIT, STAND, DOUBLE, SPLIT, BUST, BJ, soft 17, 1–3 joueurs).

## Mode diagnostic caméra

Overlay : détection, tracking ID, zone, confiance, FPS, latence pipeline.
