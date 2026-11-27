# Rapport technique — Pipeline OCR pour documents manuscrits

## 1. Énoncé du problème

L'objectif est de concevoir un pipeline OCR capable d'extraire le texte de pages manuscrites numérisées à 200 DPI en RGB. Le système doit fonctionner entièrement en local, sans accès internet ni API payante, avec un temps d'inférence inférieur à 60 secondes par page. La qualité est mesurée par le Word Error Rate (WER) et le Character Error Rate (CER) après normalisation du texte.

### Importance dans le monde réel

La reconnaissance d'écriture manuscrite est un problème crucial dans de nombreux contextes africains : numérisation d'archives administratives, traitement de formulaires médicaux dans des zones rurales, et préservation de documents historiques. Contrairement à l'OCR de texte imprimé (quasi résolu), l'écriture manuscrite reste un défi ouvert en raison de la variabilité entre les scripteurs, les styles d'écriture, et la qualité des numérisations.

## 2. Approche et méthodologie

### Modèles évalués

**Modèle 1 — doctr (pipeline retenu)**
- Détection : `db_mobilenet_v3_large` (MobileNetV3, rapide)
- Reconnaissance : `crnn_vgg16_bn` (CRNN avec décodage CTC, un seul passage)
- Architecture : détection de zones textuelles → extraction de mots → reconnaissance par CRNN
- Avantage : pipeline complet optimisé, rapide sur CPU (~16s/page)
- Limite : modèle entraîné sur du texte imprimé, pas sur de l'écriture manuscrite

**Modèle 2 — TrOCR-small-handwritten (HuggingFace)**
- Modèle : `microsoft/trocr-small-handwritten` (encoder-decoder Transformer)
- Architecture : Vision Transformer (ViT) → décodage auto-régressif
- Avantage : spécifiquement entraîné sur l'écriture manuscrite (dataset IAM)
- Limite : décodage auto-régressif très lent sur CPU (~0.4s/mot), dépassant le timeout sur les pages denses

**Modèles écartés** : Surya (crash au lancement), EasyOCR (qualité très faible), TrOCR-large (trop lent), Qwen2.5-VL (modèle HuggingFace protégé, nécessite un token), PaddleOCR (dépendance paddlepaddle non installable).

### Prétraitement

CLAHE (Contrast Limited Adaptive Histogram Equalization) avec clipLimit=2.0 appliqué sur l'image en niveaux de gris, puis reconversion en RGB. Testé contre 6 autres méthodes (image brute, CLAHE 4.0, seuillage Otsu, seuillage adaptatif, sharpen, débruitage). CLAHE 2.0 offre le meilleur compromis qualité/stabilité.

### Post-traitement

Correction orthographique avec symspellpy (dictionnaire anglais, 82 765 mots) :
- Mots de moins de 3 lettres : ignorés
- Acronymes (majuscules ≤5 lettres) : ignorés
- Autres mots : correction par distance d'édition ≤ 2, en prenant le mot le plus fréquent

Six configurations de correction testées : conservative (ed=1), agressive (ed=2), compound, word segmentation, OCR-aware, hybride. La correction agressive (ed=2, min 3 lettres) donne le meilleur WER.

## 3. Résultats

### Comparaison des configurations doctr

| Configuration            | WER    | CER    | Latence médiane |
|--------------------------|--------|--------|-----------------|
| doctr (brut)             | 67.9%  | 26.8%  | 20.5s           |
| doctr + CLAHE            | 67.2%  | 26.1%  | 20.6s           |
| doctr + CLAHE + spell    | 49.1%  | 22.9%  | 20.6s           |

### Comparaison doctr vs TrOCR (page_05)

| Modèle                       | Temps page_05 | Timeout 120s ? |
|------------------------------|---------------|----------------|
| doctr (CRNN)                 | ~20s          | Non            |
| TrOCR-small (mot par mot)    | 93.6s         | Non            |
| TrOCR-small sur page_01      | 120.0s        | Oui            |
| TrOCR-small sur page_08      | 120.6s        | Oui            |

TrOCR dépasse le timeout de 120 secondes sur 2 des 3 pages testées. Son décodage auto-régressif (~0.4s/mot) le rend inutilisable sur CPU pour des pages denses.

### Impact du pré/post-traitement

- **CLAHE seul** : réduction du CER de 0.7 point (26.8% → 26.1%), WER quasi identique (67.9% → 67.2%)
- **Spell correction** : réduction du WER de 18 points (67.2% → 49.1%)
- **Les deux combinés** : WER 49.1%, le seul résultat sous le seuil de 50%

## 4. Analyse des erreurs

### Types d'erreurs (doctr + spell correction)

L'analyse mot par mot avec alignement Levenshtein révèle trois catégories :

1. **Confusions de caractères** (~60% des erreurs) : le CRNN confond des lettres visuellement proches dans l'écriture manuscrite. Exemples : "linked" → "inked" (l manquant), "more" → "mare" (o→a), "patients" → "fatients" (p→f), "brain" → "hrain" (b→h).

2. **Corrections erronées** (~25%) : la spell correction remplace des mots mal reconnus par des mots valides mais faux. Exemple : "obesity" mal lu → corrigé en un mot sans rapport. Ces erreurs sont les plus difficiles à éliminer car le mot corrigé est un mot anglais valide.

3. **Mots manquants ou fusionnés** (~15%) : la détection rate certains mots (surtout en fin de ligne) ou fusionne deux mots adjacents.

### Faiblesse principale

doctr (CRNN) est entraîné sur du texte imprimé. Sur de l'écriture manuscrite, le CER brut de ~20-23% représente la limite fondamentale du modèle. La spell correction compense partiellement mais introduit ses propres erreurs.

## 5. Enseignements et défis

1. **Le choix du modèle de reconnaissance est le facteur limitant.** La détection fonctionne bien (db_mobilenet_v3_large), mais la reconnaissance (CRNN) n'est pas adaptée à l'écriture manuscrite.
2. **La spell correction est un levier puissant mais fragile.** Elle réduit le WER de 18 points mais dépend du dictionnaire anglais. Sur d'autres langues, elle pourrait dégrader les résultats.
3. **Le CPU est une contrainte sévère.** TrOCR, plus adapté à l'écriture manuscrite, est inutilisable à cause de sa lenteur sur CPU.
4. **Le prétraitement a un impact limité.** CLAHE améliore légèrement le contraste mais ne change pas fondamentalement la qualité de reconnaissance.

## 6. Recommandations et améliorations

1. **Accès GPU** : permettrait d'utiliser TrOCR ou des modèles VLM (Qwen2.5-VL) pour une meilleure qualité.
2. **Fine-tuning** : adapter le CRNN de doctr sur des données manuscrites améliorerait significativement le CER.
3. **Détection de langue** : avant d'appliquer la spell correction, vérifier si le texte est en anglais (% de mots dans le dictionnaire). Désactiver la correction pour les langues non couvertes.
4. **Dictionnaires multilingues** : ajouter des dictionnaires de fréquence pour les langues africaines courantes (swahili, yoruba, hausa) permettrait d'étendre la spell correction.
5. **Modèle hybride** : utiliser doctr pour la majorité des mots et TrOCR en fallback uniquement pour les mots non reconnus (16 mots sur 151 dans nos tests), limité par le budget temps restant.
