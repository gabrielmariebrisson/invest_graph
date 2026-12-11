# Rapport du 11/12/2026 — variantes, poids, décisions, architecture et état de l'art

Documents : 01 inventaire (46 variantes) · 02 architecture technique (487 lignes) · 03 poids et décisions (+ 14 CSV) ·
04 état de l'art local (390 lignes ; 04b version longue) · 05 recherche internet (90 sources avec lien, 16 de mémoire à vérifier).
Tous les chiffres de modèles portent sur 2013-2020 (walk-forward) avec le panneau d'AVANT la correction du flottant ;
2021-2022 seulement recopié de plan/11 §9 (validation lue une fois). Aucune donnée téléchargée.

## 0. Correction faite le même jour (option 1)
Flottant (10-K, fin T2) divisé par la capitalisation au jour du flottant et non par celle du jour (ig/donnees/panneau.py).
Contrôle Vanguard N-PORT 2019-09 → 2020-12 : écart total aux vrais poids S&P 3,0-3,4 % → 2,5-2,75 % ; FIS 0,52 → 1,00,
GPN 0,52 → 0,99. Reste une autre cause : flottant 10-K plus strict que l'IWF S&P (NTAP, KEYS, NOW, IR) — non corrigé.

## 1. Où on en est (01, 03)
- Scoreurs (30 graines) : IR 1,21 / 1,13 / 0,91 (L / S / G) en 2013-2020 → 0,20 / 0,16 / 0,44 en validation.
- Aucun PPO ne bat la règle fixe au critère écrit avant ; B chef_lineaire (GNN) : 5/8 blocs, +0,13 pt/an sur le scoreur.
- Poids : part active ≈ 37 %, ≈ 75 titres effectifs (indice 123) ; paris constants Apple (+2,5 à +3,7 pts, jusqu'à
  17-21 % du portefeuille en 2020), Home Depot, Disney ; contre Microsoft, Berkshire, énergie, J&J ; moins de
  mégacaps et de faible volatilité, plus de momentum et de bêta. Un mois tient souvent à 1-3 titres.
- PPO B : multiplie la règle par 0,94-1,09 ; réduit quand la volatilité monte, augmente quand le marché monte ;
  CUSUM / alerte ≈ poids nul ; pas de liquidités.

## 2. Ce que disent les deux recherches (convergences)
1. La chute hors échantillon s'explique en grande partie sans bug : décote attendue 25-45 % (AIPM), signaux publiés
   après 2010 utilisés avant leur publication (−1/3 d'alpha, JKP ; AIPM Tab. 11), meilleur de ~22-46 essais (DSR),
   bruit (erreur type de l'IR ≈ 0,7 sur 24 mois). 2021-2022 = bascule momentum → valeur / énergie / faible volatilité,
   à l'opposé de nos paris (hypothèse, à tester sur 2013-2020 par régression factorielle).
2. Sur les grandes capitalisations, les gains du ML fondent après coûts et en temps réel (Avramov-Cheng-Metzker 2023 ;
   Li-Rossi-Yan-Zheng 2025).
3. Le PPO n'a presque rien à apprendre : décision scalaire, état exogène (bandit contextuel à ~85 points), crash exclu
   de l'apprentissage ; les surcouches de volatilité calibrées sur le passé ne battent pas l'absence de timing
   (Cederburg et al. 2020, 103 stratégies).
4. Perte = IR de fenêtre : très bruitée (~60 observations pour 22-57 k paramètres) ; la littérature apprend par titre
   et par mois (MSE / rang, MSRR AIPM) avec arrêt anticipé, et construit le portefeuille à part.
5. GNN : sur banc public multi-graines (Qlib) le GNN fait moins bien que linéaire et LightGBM ; AIPM obtient mieux avec
   K scalaires par type de lien qu'avec un réseau de graphe. Retirer les voisins nous aide déjà (+0,41 pt/an).
6. Protocole : DSR, PBO/CSCV, purge et embargo absents ; le PPO v2 n'est pas un vrai walk-forward.

## 3. Pistes classées par gain attendu pour la PRÉDICTION (local + internet)
| Rang | Piste | Gain | Coût |
|---|---|---|---|
| 1 | Budget de risque actif : plafond |w − w_idx| par titre (2-3 pts), neutralité bêta/taille (pas secteur, déjà −1,43), erreur de suivi cible | moyen à fort | faible (hors ligne) |
| 2 | Filtrer chaque signal OSAP par sa date de publication | moyen | faible (hors ligne) |
| 3 | Perte par titre et par mois (MSE / rang du résiduel ou MSRR) + arrêt anticipé, construction séparée | moyen à fort | moyen |
| 4 | Données longues 1982-2023 (crises) et univers d'entraînement plus large (1 000-1 500 grandes cap.) | moyen à fort | élevé (téléchargements : accord requis) |
| 5 | 398 → ~130 colonnes (couverture ≥ 70 %, thèmes JKP, indicateur de manque) | moyen | faible |
| 6 | Témoins LightGBM / linéaire / ensemble hétérogène | moyen | faible |
| 7 | Graphe à K scalaires (ou rendement moyen des voisins par lien comme colonnes) au lieu du GNN 57 k | moyen à faible | moyen |
| 8 | Graines : moyenne des notes brutes puis échelle calibrée une fois (α = IC·σ·z) | moyen | faible |
| 9 | Gérant : règle causale sur la volatilité de l'EXCÉDENT actif ; PPO seulement sur données longues avec crises, récompense de risque | moyen (risque) / faible (IR) | moyen |
| — | Mesure : DSR, PBO, registre des essais, attribution factorielle, contrôle négatif du PPO | fiabilité (pas prédiction) | faible |

## 4. Décisions pour l'utilisateur
- Les pistes 1, 2, 5, 6, 8 et la mesure se font hors ligne, sur 2013-2020 ; la validation 2021-2022 est consommée :
  il faudra une nouvelle période réservée (boucle 1982-2023) pour juger toute amélioration.
- La recherche internet recommande de RETIRER le PPO (piste 9) ; c'est contraire à la conviction de l'utilisateur
  (plan/11 §8 bis) : à trancher. Lecture neutre : le PPO n'a pas encore eu de données où il pourrait apprendre (crises).
- Tous les modèles devront être réentraînés sur le panneau corrigé (flottant) avant toute nouvelle comparaison.
