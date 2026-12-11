# Ablation prioritaire du 09/12/2026 — walk-forward hors échantillon sur l'entraînement (≤ 2020-12, hors stress)
Réentraînement tous les 6 mois (démarrage à chaud, fenêtre 36-60 mois), 3 graines, 1 processus.
Portefeuille w = softmax(log w_indice + note), net du spread × rotation. Aucun mois de validation ni de test lu.
Critère écrit AVANT : retirer seulement si IR ET IC meilleurs pour 3 graines sur 3.

| variante | graine 0 (exc, IR, IC) | graine 1 | graine 2 | moyenne | graines mieux sans |
|---|---|---|---|---|---|
| complet | +0,84 %, 0,30, 0,0077 | +1,52 %, 0,59, 0,0054 | +1,10 %, 0,49, 0,0022 | +1,15 %, 0,46, 0,0051 | — |
| sans_gnn | +1,63 %, 0,41, 0,0158 | +2,67 %, 0,73, 0,0082 | +1,31 %, 0,41, 0,0085 | +1,87 %, 0,52, 0,0108 | 2/3 → garder |
| sans_tous_ajouts | +2,17 %, 0,82, 0,0043 | +1,13 %, 0,38, 0,0088 | +1,65 %, 0,70, 0,0089 | +1,65 %, 0,63, 0,0073 | 1/3 → garder |
| complet_blocs2 | +1,71 %, 0,61, 0,0002 | en cours | | | (65 min/graine) |
| sans_gnn_d32 (dim 32, ridge 1e-3, epoques_suite 15) | +1,95 %, 0,75, 0,0164 | +1,80 %, 0,65, 0,0038 | +1,11 %, 0,45, 0,0147 | +1,62 %, 0,62, 0,0116 | 2/3 contre sans_gnn |
| sans_gnn_f120, complet_d32 | en cours | | | | |

Journaux : resultats/journaux/ablation_prioritaires_20261209_1600.log et ablation_prioritaires_suite_*.log.
Constat : en moyenne, moins de modèle (sans GNN) ou moins de colonnes (sans ajouts) fait MIEUX sur les 3 mesures ;
écart entre graines du même ordre que l'écart entre variantes ; IC faible (0,005-0,011).

Reproductibilité : sans_gnn relancé → mêmes chiffres (graines 0, 1, 2).
Contrôle négatif (test de fumée, sans_gnn 2 graines, réentraînement espacé) : notes mélangées → IC 0,0004 ± 0,0044,
IR −0,27 ± 0,40 (frais de rotation) ; graines combinées (2) : IC 0,0155, IR 0,52.
Objectif de l'utilisateur : « bon » = +1,5 à +2,5 %/an, IR 0,55-0,80 ; « très bon » = IR 0,80-1,10, net, hors échantillon.
Meilleur actuel : sans GNN dim 32, IR moyen 0,62, IC 0,0116, instable entre graines.
Chercheur (sources locales, 09/12) : effets de liens robustes = colonnes simples (rendement du dernier mois des liés :
Cohen-Frazzini, Ali-Hirshleifer) ; IC 0,001-0,011 typique en S&P 500 (BlindTrade) ; GKX : petit réseau régularisé + ensemble.

## Soir du 09/12 — variantes de modélisation (même panneau, sans GNN sauf mention), 3 graines
Moyennes des graines seules (IR, IC) puis 3 graines COMBINÉES (scoreur.agreger) :
| variante | IR moyen | IC moyen | combinée : excédent, IR, IC |
|---|---|---|---|
| sans_gnn (dim 64) | 0,52 | 0,0108 | +1,32 %, 0,57, 0,0117 |
| sans_gnn_d32 (dim 32, ridge 1e-3) | 0,62 | 0,0116 | +1,61 %, 0,78, 0,0115 |
| sans_gnn_f120 (fenêtre 120 mois) | 0,69 | 0,0099 | +1,34 %, 0,68, 0,0103 |
| complet_d32 (GNN dim 32) | 0,43 | 0,0081 | +0,91 %, 0,47, 0,0092 |
| complet_blocs2 (GNN 2 blocs) | g0 0,61 / g1 0,32 | 0,0002 / 0,0047 | — |
| m_rang (perte IC de rang, rendement résiduel au secteur) | −0,21 | −0,0023 | −1,02 %, −0,41, −0,0030 |
| m_mixte (0,7 rang + 0,3 IR) | 0,63 | 0,0124 | +1,53 %, 0,73, 0,0129 |
| m_rang_reg (rang + dropout 0,2 + arrêt anticipé 6 mois) | 0,18 | 0,0142 | +0,87 %, 0,26, 0,0131 |
| m_rang_f120 | −0,27 | <0 | IR −0,43 |
| m_rang_reg_f120 | −0,07 | 0,0064 (−0,013 à +0,026) | IR 0,04 |
| m_lineaire_rang (plancher linéaire) | ≈0 | 0,0098 | IR 0,01 |
Portefeuille ADDITIF borné (w = max(w_idx + κ z/N, 0)) sur les mêmes notes : PIRE partout (IR 0,05-0,18, baisse quand κ
monte, excédent ≈ +0,15 %/an) → softmax multiplicatif gardé. Contrôle négatif : IC 0,000 ± 0,005, IR −0,3 ± 0,4.
Constats : perte de rang pure = sur-apprentissage (IC < 0) ; régularisée = meilleur IC mais IR faible (pas de pénalité
de rotation ?) ; plancher linéaire ≈ même IC que le réseau ; fenêtre 120 aide l'IR avec la perte IR mais pas avec le rang ;
GNN toujours en dessous du sans-GNN. Meilleurs : sans_gnn_d32 combinée IR 0,78 ; m_mixte combinée IR 0,73, IC 0,013.
Colonnes de voisins (rendement passé des liés : TNIC 84 %, co-mentions 82 %, clients 7 %) codées, pas encore testées.

## Soir du 09/12 — 8 variantes de la recherche internet (même panneau de 15 h 25), 3 graines combinées
| variante | excédent, IR, IC combinés | verdict (critère : IR ≥ 0,83, IC ≥ 0,010, aucune graine en baisse) |
|---|---|---|
| 1 ens_hetero (d32 + f120 + mixte, 9 modèles) | +1,47 %, 0,79, 0,0118 | non |
| 2 lissage (κ choisi sur 2013-2015 : 0 = pas de lissage) | — | non (après correction : κ = 0 n'était pas candidat au premier essai → faux positif 1,18) |
| 3 neutralité sectorielle | +0,27 %, 0,20, 0,0142 | non — la performance vient des paris ENTRE secteurs |
| 4 m_mixte_rot | +1,28 %, 0,50, 0,0068 | non |
| 5 m_ir_h136 (horizons 1/3/6, embargo) | −0,35 %, −0,20, −0,0017 | non |
| 6 m_d32_decroiss (120 mois, demi-vie 36) | +1,61 %, 0,80, 0,0090 | non (proche) |
| 8 m_d32_lin50 (0,5 réseau + 0,5 linéaire) | +2,14 %, 0,88, 0,0175 | seuil combiné atteint ; graine 1 (IR 0,21) < réf (0,65) → condition « aucune graine en baisse » non remplie |
| 7 retournement secteur + saisonnalité | après reconstruction | |
complet_blocs2 (3 graines) : IR moyen 0,52, IC 0,0034.

## Nuit du 09/12 — GNN régularisé et analyse des décisions (nouveau panneau)
m_gnn_d32_lin50 (GNN + d32 + 0,5 linéaire), 3 graines : IR 0,86 / 0,69 / 0,51 ; combiné +1,71 %, IR 0,81, IC 0,0067
(sans GNN, même réglage : IR 0,99). Ensemble GNN + sans GNN (6 modèles) : IR 0,92.
Sous-groupes (scripts/analyse_sous_groupes.py) : le GNN est MEILLEUR sur les entrées récentes dans l'indice (IC 0,0275,
t 1,49 contre 0,0192) et sur les titres aux données manquantes (0,0059 contre 0,0042) ; moins bon ailleurs.
Décisions de m_d32_lin50 (scripts/analyse_decisions.py → analyse_decisions_m_d32_lin50.md) : excédent +2,26 %/an =
allocation sectorielle +1,13 + sélection +1,37 − frais 0,25 ; part active 40 %, rotation 27 %/mois ; tilts : petites
capitalisations, moins liquides, bêta +0,07 (corrélé +0,24 avec l'excédent du mois), momentum, saisonnalité ; notes
pilotées par la valeur et la qualité des flux (fcf_ev, score_lbo, cfp) et CONTRE la croissance des actifs, l'investissement
et les émissions d'actions (anomalies connues) ; pires mois = ventes paniques à forte volatilité (2018-10, 2015-12).

## Annonces et grandes capitalisations (question de l'utilisateur, 09/12 nuit)
Sur les 50 plus grosses capitalisations : la note du modèle est corrélée +0,12 à la surprise de résultats, −0,15 au
nombre d'événements 8-K, −0,09 aux articles de presse ; mais ces colonnes ne prédisent presque rien du rendement du
mois suivant (corrélations −0,05 à +0,01 ; articles −0,05). Décision mensuelle en fin de mois : l'annonce est déjà dans
le prix (Martineau 2022). La sous-pondération des grandes vient du biais de taille (−0,12), pas des annonces.

## État au 09/12 au soir — ce qu'il faut améliorer
Meilleur : m_d32_lin50 (d32 + 0,5 linéaire, sans GNN, perte IR), nouveau panneau, 3 graines combinées : +2,26 %/an,
IR 0,99, IC 0,0095 (t ≈ 1 : classement non significatif seul). Points faibles : (1) une part du gain vient d'expositions
(bêta +0,07 corrélé +0,24 à l'excédent, petites capitalisations −0,12, moins liquides) qui ont payé en marché haussier
2013-2020 ; (2) pertes dans les ventes paniques à forte volatilité ; (3) rotation 27 %/mois, part active 40 % ;
(4) IC négatif en marché calme, positif en marché agité ; (5) instabilité entre graines (IR 0,49 à 1,21) ;
(6) GNN meilleur seulement sur les entrées récentes et les données incomplètes ; (7) colonnes de voisins inutiles,
retournement secteur + saisonnalité utiles. Le PPO (agent RL qui module les paris) n'est pas encore entraîné.

## DÉCISION de l'utilisateur (09/12/2026, nuit) : GEL des variantes
Plus de nouvelles variantes avant l'entraînement complet (≈ 25 variantes déjà testées sur 2013-2020 : biais du gagnant ;
écarts dans le bruit, erreur type de l'IR ≈ 0,3). Suite : CLOUD_FINAL (6 variantes, 10 graines, réentraînement mensuel)
→ PPO → lecture de la validation 2021-2022 (2022 = marché baissier : juge le risque bêta/taille) → seulement ensuite,
quelques améliorations justifiées. Pistes en attente (plan fusionné architecte + état de l'art local + internet) :
règle de volatilité (note × min(1, σ_cible/σ)), neutralisation bêta/taille/liquidité (pas les secteurs), bandes de
non-transaction, budget de part active 25-30 %, ensemble 10 graines × fenêtres 60/120, PPO à 1-2 décisions comparé à la
règle fixe. Précaution : une amélioration décidée APRÈS la validation se juge sur le test (une seule fois).
