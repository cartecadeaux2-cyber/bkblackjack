# BK Blackjack Live

Blackjack **physique** assisté caméra : téléphone caméra (CV locale) → événements structurés → serveur temps réel → UI croupier.

Voir [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) pour le plan technique complet.

## Démarrage local

```bash
npm install
npm run dev:server
npm run dev:web
```

- Croupier : http://localhost:5173
- Caméra : créée via QR après session (`/camera/XXXXXX`)
- API health : http://localhost:8787/api/health

## Tests

```bash
npm run test:engine
npm run test -w @bk/vision
```

## Déploiement gratuit

- **Frontend** → Netlify (`netlify.toml`, publish `apps/web/dist`)
- **API + Socket.IO** → Render Free (`render.yaml`, health `/api/health`)
- UptimeRobot : ping `/api/health` toutes les 5 min

Variables Netlify : `VITE_API_URL`, `VITE_WS_URL`, `VITE_PUBLIC_WEB_URL`  
Variables Render : `FRONTEND_ORIGIN`, `PUBLIC_WEB_URL`

## Rôles

| Appareil | URL | Rôle |
|----------|-----|------|
| Maître | `/` | UI croupier, QR, moteur via serveur |
| Caméra | `/camera/:sessionId` | Capture + VisionPipeline locale |
