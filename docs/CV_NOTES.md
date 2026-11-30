# Notes Computer Vision (fiabilité réelle)

## Pipeline (réel, pas une démo string-matching)

1. **Calibration** — 4 coins → homographie 3×3 → plan table virtuel + ROI P1/P2/P3/DEALER/BET  
2. **CardDetector** — baseline table vide + score de zone (présence). Canvas process **opacity:0** (jamais `display:none` — sinon frames noires mobile).  
2b. **YOLO** — YOLOv8n playing-cards ONNX (`/models/playing-cards.onnx`) via onnxruntime-web.  
   **Critique :** le modèle détecte les *index* de cartes → inference sur **chaque ROI zone** letterboxée en 320² (pas le frame table entier). Conf ≈ 0.12.  
   Panel diagnostic : CAMERA / FRAME / YOLO / DETECTIONS + logs `frame → preprocess → infer → hits → zone`.  
3. **ObjectTracker** — association IoU, identité persistante, MOVING → CANDIDATE → CONFIRMED  
4. **CardClassifier** — warp bilinéaire du crop → détection face-down → NCC vs banque de templates rang/couleur  
5. **MarkerDetector** — seuils HSV rouge/bleu → blobs circulaires → zone joueur → event one-shot + cooldown serveur  

## Templates

Au démarrage, `buildProceduralTemplates()` génère des glyphes (A…K, ♥♦♣♠) pour le matching NCC.

**Pour maximiser la fiabilité sur VOTRE jeu physique :**

1. Photographiez chaque index de carte (coin haut-gauche) sous l’éclairage de table  
2. Remplacez la banque via `classifier.setTemplates(...)`  
3. Recalibrez la table si le téléphone bouge  

Sans templates photo, le système :

- détecte et tracke les objets carte dans les zones  
- marque `HIDDEN` les faces cachées  
- envoie `NEEDS_CONFIRMATION` plutôt que d’inventer un rang  
- permet la correction manuelle côté croupier  

C’est volontairement **conservateur** (priorité fiabilité).

## Performance mobile

- Traitement à ~640 px de large  
- ROI only après calibration  
- Budget frame ~40 ms cible  
- Aucun flux vidéo vers le serveur — uniquement événements JSON  

## Alternative si WASM trop lent

Fallback documenté : envoyer uniquement le crop rectifié (~120×180) au serveur pour classification — jamais la vidéo complète.
