# 01 — Inventaire complet des variantes évaluées (état au 11/12/2026)

Rédigé le 11/12/2026, en lecture seule. Aucun calcul n'a porté sur un mois ≥ 2021-01. Les chiffres 2021-2022 sont
**recopiés** de `plan/11_VARIANTES_ET_RESULTATS.md` §9 (l. 173-204) et de `resultats/verification/validation_2021_2022.csv`.
Ils sont marqués **« validation (lue une fois) »** et ne sont combinés à aucun autre chiffre. `journal_test.jsonl` et la
période de test n'ont pas été lus.

## ⚠ Avertissement : tous ces résultats datent du panneau d'AVANT la correction du flottant (11/12/2026)

Toutes les variantes ci-dessous (ablation, tableau à 30 graines, entraînement final, PPO réduit, PPO v2, règle fixe,
indice, validation 2021-2022) ont été mesurées avec le panneau d'**avant** la correction du flottant du 11/12/2026.
Le défaut : dans le réplicat, les poids des sociétés qui ont fusionné étaient faux (flottant du 10-K divisé par la
capitalisation actuelle, d'où une sous-pondération après une fusion ou une émission : FIS, GPN, RTX, CI…). L'écart
total aux vrais poids S&P passe de 3,2 % à 2,6 % après correction (chiffres de la demande du 11/12 ; voir aussi
`tableau_partage.jsonl`, entrée du 2026-12-11T07:50, test `tests/regression/test_flottant_meme_date.py`).

`w_idx` sert à trois endroits : l'ancre du portefeuille (w ∝ w_idx·exp(note)), la référence des excédents de l'ablation
et la ligne « indice ». **Chaque excédent, chaque IR et chaque écart de ce document peut donc bouger.** Les classements
serrés (écarts < 0,3 d'IR, soit environ une erreur type) ne doivent pas être tenus pour acquis avant une nouvelle mesure.

### Deux références différentes pour « l'excédent » (à lire avant les tableaux)
- **Scoreurs, ablation, portefeuille, tableau final, §3** (`scripts/ablation_sources.py:mesurer`,
  `scripts/ablation_ensemble.py:29`) : excédent = rendement du portefeuille − **rendement du réplicat** `w_idx`
  (renormalisé sur les titres disponibles), net du spread × rotation. Annualisation : moyenne mensuelle × 12.
  **Ce n'est pas l'excédent sur le S&P 500 total (^SP500TR).**
- **PPO réduit, PPO v2, règle fixe, scoreur seul (m = 1), indice et validation** (`ig/env.py:40,67`,
  `scripts/entrainer_ppo_reduit.py:46`, `scripts/entrainer_ppo_v2.py:54`, `scripts/valider_2021_2022.py:63`) :
  log-excédent net (spread et ordre minimal) sur **^SP500TR (S&P 500 dividendes réinvestis)**.
  Annualisation : expm1(moyenne × 12).
- Sur 2013-2020, le réplicat suit presque le S&P total : +0,13 %/an (IR 0,40) sur 2013-2016 et −0,12 %/an (IR −0,25)
  sur 2017-2020 (`final_scores_*/ppo_reduit_blocs.csv`, lignes `indice`). Les deux références y sont donc comparables à
  ±0,15 pt/an près. En 2021-2022, l'écart est de +0,49 %/an (validation, lue une fois ; `plan/11` l. 202-204).
  Dans les tableaux, la colonne « (a) excédent » indique toujours sa référence.

Abréviations : **L** = m_d32_lin50_sans_voisins, **S** = m_d32_sans_voisins, **G** = m_gnn_d32_lin50 (GNN) ;
« WF » = walk-forward hors échantillon sur l'entraînement 2013-2020 (85 mois, hors stress) ; « 3g / 30g » = graines ;
« comb. » = notes des graines combinées (`scoreur.agreger`) ; « moy. » = moyenne des mesures par graine.

---

## 0. Synthèse : les meilleures variantes par famille

| famille | variante | protocole | (a) excédent/an | IR | écart à la référence de la famille | verdict | validation (lue une fois) |
|---|---|---|---|---|---|---|---|
| scoreur | **m_d32_lin50_sans_voisins (L)** | WF, 30g comb. | +2,66 % (réplicat) | 1,21 | +0,41 pt/an, +0,12 IR contre m_d32_lin50 | choisi | +0,58 %/an, IR 0,196, fragile |
| scoreur | m_d32_sans_voisins (S) | WF, 30g comb. | +2,33 % (réplicat) | 1,13 | +0,05 pt/an, +0,05 IR contre sans_gnn_d32 | choisi | +0,46 %/an, IR 0,157, fragile |
| scoreur | m_gnn_d32_lin50 (G) | WF, 30g comb. | +1,69 % (réplicat) | 0,91 | −0,56 pt/an, −0,18 IR contre m_d32_lin50 (sans GNN) | choisi (comparateur du graphe) | +1,21 %/an, IR 0,439 (meilleur des 3), fragile |
| scoreur (3g) | m_d32_lin50 (nouveau panneau) | WF, 3g comb. | +2,26 % (réplicat) | 0,99 | — | meilleur à 3 graines | — |
| portefeuille | ens_hetero m_d32_lin50 + GNN | WF, 6 modèles | +1,94 % (réplicat) | 0,92 | −0,32 pt/an, −0,07 IR contre m_d32_lin50 | non | — |
| règle | volatilité (« règle fixe ») sur G | blocs 2013-16/17-20, 85 mois | +1,87 % (S&P TR) | 1,15 | +0,03 pt/an, +0,18 IR contre le scoreur seul G | référence à battre | +0,33 %/an, IR 0,186 |
| PPO réduit | sans_liq sur G | 2 blocs, 10g | +1,79 % (S&P TR) | 0,92 | −0,05 pt/an, −0,05 IR contre le scoreur seul | non (0/10 sur 2017-20) | — |
| PPO réduit | residuel sur G | 2 blocs, 10g | +1,57 % (S&P TR) | 1,00 | −0,27 pt/an, +0,02 IR contre le scoreur seul | non | — |
| PPO réduit (pire) | libre_long sur S | 2 blocs, 10g | −4,36 % (S&P TR) | −0,54 | −6,87 pt/an, −1,63 IR contre le scoreur seul | non | — |
| PPO v2 | **B chef_lineaire sur G** | 8 blocs annuels, 10g | +1,90 % (S&P TR, moy. 8 blocs) | 1,313 (moy. des IR annuels) | +0,13 pt/an contre le scoreur seul, +0,03 contre la règle ; 5/8 blocs, IC80 bas −0,002 | non retenu de justesse | +0,29 %/an, IR 0,168 (règle : +0,33, 0,186) |
| PPO v2 | C ens_abstention sur G | 8 blocs, 10g | +1,98 % (S&P TR, moy. 8 blocs) | 1,308 | +0,21 pt/an contre le scoreur seul, +0,11 contre la règle ; 4/8, IC80 bas −0,019 | non | — |
| PPO v2 (sans RL) | P3 cusum | 8 blocs | +1,81 à +2,09 % | 1,17-1,27 | 0/8 blocs partout | non | — |
| indice | réplicat `w_idx` | blocs | +0,13 / −0,12 % (S&P TR) | 0,40 / −0,25 | — | contrôle | +0,49 %/an, IR 1,386 (anomalie) |

---

## 1. Scoreurs : ablation et variantes de modélisation (WF 2013-2020, excédent sur le RÉPLICAT)

Critères écrits avant :
- ablation : retirer seulement si l'IR **et** l'IC sont meilleurs pour 3 graines sur 3 (`ablation_prioritaire_20261209.md:4`) ;
- recherche internet : IR ≥ 0,83, IC ≥ 0,010 et aucune graine en baisse (`plan/11:34`).

La colonne (c) donne la différence avec la référence de l'ablation quand la variante retire une source ou un bloc du
modèle. Elle n'est calculée que dans un même lancement (même panneau, mêmes graines). Les écarts sont des
soustractions de chiffres publiés, tous ≤ 2020-12.

### 1.1 Ablation prioritaire (09/12 après-midi, 3g, réentraînement tous les 6 mois, panneau du 09/12)
| variante | famille | protocole | (a) excédent/an | IR | IC | (c) écart à « complet » | verdict (graines mieux sans) | source |
|---|---|---|---|---|---|---|---|---|
| complet (GNN dim 64) | scoreur (référence) | WF, 3g moy. | +1,15 % | 0,46 | 0,0051 | — | référence | `ablation_prioritaire_20261209.md:8` ; `plan/11:11` |
| sans_gnn | scoreur, retire le GNN | WF, 3g moy. | +1,87 % | 0,52 | 0,0108 | +0,72 pt/an ; IR +0,06 ; IC +0,0057 | 2/3 → GNN gardé | `ablation_prioritaire_20261209.md:9` |
| sans_tous_ajouts | scoreur, retire 23 sources (AJOUTS, `scripts/ablation_sources.py:28`) | WF, 3g moy. | +1,65 % | 0,63 | 0,0073 | +0,50 pt/an ; IR +0,17 ; IC +0,0022 | 1/3 → gardées | `ablation_prioritaire_20261209.md:10` |
| complet_blocs2 (GNN 2 blocs de messages) | scoreur, modèle | WF, 3g moy. | +1,44 % | 0,53 | 0,0034 | +0,29 pt/an ; IR +0,07 ; IC −0,0017 | — (`plan/11:15` disait « à compléter ») | `resultats/journaux/ablation_prioritaires_suite_20261209_1722.log:11` |
| sans_<source> pour chaque source (`TOUTES`, `scripts/ablation_sources.py:33`) | scoreur, retire une source | défini, jamais lancé sur le panneau actuel | non mesuré | non mesuré | non mesuré | non mesuré | plan/10 F2 non cochée | `plan/10:207` |
| l50_sans_<source> (SOURCES_L50, sur le meilleur modèle) | scoreur, retire une source | défini (`scripts/ablation_sources.py:93-97`), jamais lancé | non mesuré | non mesuré | non mesuré | non mesuré | — | aucune sortie trouvée |
| m_gnn_rang, m_gnn_rang_reg, m_gnn_rang_reg_f120 | scoreur GNN + perte de rang | définis (`scripts/ablation_sources.py:76-78`), jamais lancés | non mesuré | non mesuré | non mesuré | — | retirés de CLOUD_FINAL | — |

Contrôle négatif (notes mélangées, sans_gnn, 2g) : IC 0,0004 ± 0,0044, IR −0,27 ± 0,40 (`ablation_prioritaire_20261209.md:20-21`).

### 1.2 Variantes de modélisation (09/12 au soir, 3g, panneau de 15 h 25, sans GNN sauf mention)
Pour chaque variante : graines combinées, puis entre parenthèses la moyenne des graines.

| variante | famille | protocole | (a) excédent/an comb. (moy.) | IR comb. (moy.) | IC comb. | (c) écart à la référence | verdict | source |
|---|---|---|---|---|---|---|---|---|
| sans_gnn (dim 64) | scoreur | WF 3g | +1,32 % (+1,87 %) | 0,57 (0,52) | 0,0117 | — | — | `ablation_ensemble_20261209_1821.log:5` ; `ablation_pistes_20261209_1821.log:16` |
| sans_gnn_d32 (dim 32, ridge 1e-3) | scoreur | WF 3g | +1,61 % (+1,62 %) | 0,78 (0,62) | 0,0115 | contre sans_gnn : +0,29 pt/an, +0,21 IR | 2/3 contre sans_gnn | `ablation_ensemble_20261209_1821.log:11` ; `plan/11:23` |
| sans_gnn_f120 (fenêtre 120 mois) | scoreur | WF 3g | +1,34 % (+2,16 %) | 0,68 (0,69) | 0,0103 | — | — | `ablation_ensemble_20261209_1821.log:17` |
| complet_d32 (GNN dim 32) | scoreur avec GNN | WF 3g | +0,91 % (+0,98 %) | 0,47 (0,43) | 0,0092 | ablation du GNN : sans_gnn_d32 − complet_d32 = +0,70 pt/an, +0,31 IR | GNN en dessous | `ablation_ensemble_20261209_1821.log:23` |
| m_rang (perte IC de rang) | scoreur | WF 3g | −1,02 % (−1,10 %) | −0,41 (−0,21) | −0,0030 | contre sans_gnn_d32 : −2,63 pt/an | sur-apprentissage | `ablation_m_ensemble_20261209_1936.log:5` |
| m_mixte (0,7 rang + 0,3 IR) | scoreur | WF 3g | +1,53 % (+1,37 %) | 0,73 (0,63) | 0,0129 | −0,08 pt/an, −0,05 IR | — | `ablation_m_ensemble…:14` |
| m_rang_reg (dropout 0,2, arrêt 6 mois) | scoreur | WF 3g | +0,87 % (+0,62 %) | 0,26 (0,18) | 0,0131 | −0,74 pt/an | — | `ablation_m_ensemble…:23` |
| m_rang_f120 | scoreur | WF 3g | −0,94 % (−0,83 %) | −0,43 (−0,27) | −0,0019 | — | (« à compléter » dans `plan/11:29`, complété ici) | `ablation_m_ensemble…:32` ; `ablation_m_20261209_1936.log:25` |
| m_rang_reg_f120 | scoreur | WF 3g | +0,10 % (−0,07 %) | 0,04 (−0,07) | 0,0072 | — | — | `ablation_m_ensemble…:41` |
| m_lineaire_rang (ridge, perte de rang) | scoreur linéaire | WF 3g | +0,02 % (+0,02 %) | 0,01 (0,01) | 0,0099 | — | plancher | `ablation_m_ensemble…:50` |
| m_mixte_rot (pénalité de lissage) | scoreur (internet n° 4) | WF 3g | +1,28 % (+1,12 %) | 0,50 (0,41) | 0,0068 | — | non | `ablation_m2_ensemble_20261209_2009.log:5` |
| m_ir_h136 (horizons 1/3/6, embargo) | scoreur (internet n° 5) | WF 3g | −0,35 % (−0,17 %) | −0,20 (−0,11) | −0,0017 | — | non | `ablation_m2_ensemble…:11` |
| m_d32_decroiss (120 mois, demi-vie 36) | scoreur (internet n° 6) | WF 3g | +1,61 % (+1,60 %) | 0,80 (0,65) | 0,0090 | contre sans_gnn_d32 : 0,00 pt/an, +0,02 IR | non (proche) | `ablation_m2_ensemble…:17` |
| m_d32_lin50 (0,5 réseau + 0,5 linéaire), panneau de 15 h 25 | scoreur (internet n° 8) | WF 3g | +2,14 % (+2,37 %) | 0,88 (0,70) | 0,0175 | +0,53 pt/an, +0,10 IR | seuil atteint, mais graine 1 (IR 0,21) < réf. | `ablation_m2_ensemble…:23` ; `plan/11:44` |

### 1.3 Nouveau panneau (nuit du 09/12, 3g) : sources « voisins » et « retour_saison », GNN régularisé
La référence d'ablation est sans_gnn_d32 pour les variantes `m_d32_sans_*` (`scripts/ablation_sources.py:71`).

| variante | famille | protocole | (a) excédent comb. (moy.) | IR comb. (moy.) | IC comb. | (c) écart à la référence | verdict | source |
|---|---|---|---|---|---|---|---|---|
| sans_gnn_d32 (nouveau panneau) | scoreur (référence) | WF 3g | +1,83 % (+2,10 %) | 0,87 (0,68) | 0,0117 | — | référence | `ablation_voisins_ensemble_20261209_2105.log` (`sans_gnn_d32 COMBINÉE`) ; `ablation_voisins_20261209_2105.log:16` |
| m_d32_lin50 (nouveau panneau) | scoreur | WF 3g | +2,26 % (+2,55 %) | 0,99 (0,83) | 0,0095 | — | meilleur à 3g | idem (`m_d32_lin50 COMBINÉE`) ; `ablation_prioritaire_20261209.md:80` |
| m_d32_sans_voisins | scoreur, retire `voisins_rendements` | WF 3g | +2,13 % (+2,77 %) | 0,94 (0,86) | 0,0107 | +0,30 pt/an ; IR +0,07 ; IC −0,0010 (IR mieux 3/3, IC 2/3) | voisins jugés inutiles | idem (`m_d32_sans_voisins COMBINÉE`) |
| m_d32_sans_retour_saison | scoreur, retire `retour_saison` (variante 7) | WF 3g | +1,26 % (+1,89 %) | 0,56 (0,63) | 0,0099 | −0,57 pt/an ; IR −0,31 ; IC −0,0018 | source utile, gardée | idem (`m_d32_sans_retour_saison COMBINÉE`) ; `ablation_voisins_20261209_2105.log:19` |
| m_gnn_d32_lin50 | scoreur avec GNN | WF 3g | +1,71 % (+1,77 %) | 0,81 (0,69) | 0,0067 | contre m_d32_lin50 : −0,55 pt/an ; IR −0,18 | GNN en dessous | `ablation_prioritaire_20261209.md:63-64` ; `ablation_gnn_l50_20261209_2131.log:7` |

### 1.4 Tableau final T (cloud et Mac, 30g, réentraînement mensuel, WF 2013-2020, 85 mois)
| variante | famille | (a) excédent comb. | IR comb. | IC | IR 2013-16 / 2017-20 | IR par graine (moy ± sd, min) | IR hasard | (c) écart à la référence | verdict | source |
|---|---|---|---|---|---|---|---|---|---|---|
| m_d32_lin50_sans_voisins (L) | scoreur, retire voisins | +2,66 % | 1,21 | 0,0124 | 0,89 / 1,49 | 1,02 ± 0,19, 0,56 | −0,27 ± 0,47 | contre m_d32_lin50 : +0,41 pt/an ; IR +0,12 ; IC −0,0018 | choisi | `tableau_final.csv:2` ; `plan/11:54` |
| m_d32_sans_voisins (S) | scoreur, retire voisins | +2,33 % | 1,13 | 0,0138 | 0,86 / 1,37 | 0,94 ± 0,22, 0,34 | −0,39 ± 0,53 | contre sans_gnn_d32 : +0,05 pt/an ; IR +0,05 ; IC −0,0009 | choisi | `tableau_final.csv:3` |
| m_d32_lin50_decroiss | scoreur | +2,26 % | 1,13 | 0,0124 | 0,94 / 1,30 | 0,96 ± 0,23, 0,44 | −0,15 ± 0,28 | — | non choisi | `tableau_final.csv:4` |
| m_d32_lin50 | scoreur | +2,25 % | 1,08 | 0,0142 | 1,02 / 1,17 | 0,91 ± 0,29, 0,06 | −0,29 ± 0,47 | — (référence de L) | non choisi | `tableau_final.csv:5` |
| sans_gnn_d32 | scoreur | +2,28 % | 1,08 | 0,0147 | 0,95 / 1,20 | 0,91 ± 0,31, 0,21 | −0,35 ± 0,26 | — (référence de S) | non choisi | `tableau_final.csv:6` |
| m_gnn_d32_lin50 (G) | scoreur avec GNN | +1,69 % | 0,91 | 0,0118 | 0,75 / 1,05 | 0,80 ± 0,25, 0,24 | −0,22 ± 0,38 | ablation du GNN (m_d32_lin50 − G) : +0,56 pt/an, +0,18 IR | choisi (comparateur) | `tableau_final.csv:7` |

Autres mesures des mêmes variantes, hors tableau T :
- moyennes par graine du cloud (pas 1, 30g) : sans_gnn_d32 +2,78 % / IR 0,85, S +2,71 % / 0,86,
  m_d32_lin50_decroiss +2,87 % / 0,97 (`ablation_sources.csv:2-4`, `ablation_sources_graines.csv`) ;
- G, moyenne de 25 graines : +2,23 % / IR 0,79 (`cloud_20261210_1641/ablation_sources.csv:2`) ;
- m_d32_lin50, 1 graine (lancement interrompu) : +1,00 % / 0,54 (`cloud_20261210_1330/ablation_sources.csv:2`).

Ces moyennes par graine sont plus élevées en excédent et plus basses en IR que les graines combinées : la
combinaison réduit l'excédent mais lisse les notes.

### 1.5 Entraînement final et cohérence (§3) : notes scellées sur 85 mois 2013-2020
| variante | final : excédent/an (réplicat) | IR | référence T | source |
|---|---|---|---|---|
| L | +2,31 % | 1,11 | 1,21 | `plan/11:68` |
| S | +2,65 % | 1,18 | 1,13 | `plan/11:69` |
| G | +1,94 % | 1,03 | 0,91 | `plan/11:70` |

### 1.6 Variantes de portefeuille, sans réentraînement
| variante | famille | protocole | (a) excédent/an (réplicat) | IR | IC | écart à la référence | verdict | source |
|---|---|---|---|---|---|---|---|---|
| référence m_d32_lin50 (3 modèles) | — | WF 85 mois | +2,26 % | 0,99 | 0,0095 | — | — | `ablation_portefeuille.csv:2` |
| ens_hetero (m_d32_lin50 + G, 6 modèles), nouveau panneau | portefeuille | WF 85 mois | +1,94 % | 0,92 | 0,0092 | −0,32 pt/an ; IR −0,07 | non | `ablation_portefeuille.csv:3` |
| ens_hetero (d32 + f120 + mixte, 9 modèles), panneau de 15 h 25 | portefeuille | WF 3g | +1,47 % | 0,79 | 0,0118 | contre sans_gnn_d32 3g : −0,14 pt/an ; IR +0,01 | non | `plan/11:37` ; `ablation_prioritaire_20261209.md:52` |
| neutre_sect (m_d32_lin50) | portefeuille | WF 85 mois | +0,83 % | 0,64 | 0,0168 | −1,43 pt/an ; IR −0,35 | non (le gain vient des paris entre secteurs) | `ablation_portefeuille.csv:4` |
| neutralité sectorielle (ancien panneau) | portefeuille | WF 3g | +0,27 % | 0,20 | 0,0142 | — | non | `plan/11:39` |
| ens_hetero + neutre | portefeuille | WF 85 mois | +0,47 % | 0,38 | 0,0172 | −1,79 pt/an ; IR −0,61 | non | `ablation_portefeuille.csv:5` |
| lissage κ (κ choisi sur 2010-2015 = 0, donc aucun lissage) | portefeuille | mois 2016-2020 (54) | +2,80 % (= référence) | 1,15 (= référence) | 0,0064 | 0 (κ = 0) | non (faux positif 1,18 corrigé) | `ablation_portefeuille.csv:6-11` ; `plan/11:38` |
| portefeuille additif borné κ = 0,5 / 1 / 2 | portefeuille | WF 3g comb., 8 scoreurs | ≈ −0,61 à +0,17 % | −0,19 à +0,18 (ex. sans_gnn_d32 : 0,17 / 0,11 / 0,06 contre 0,78 en softmax) | inchangé | IR −0,6 environ contre le softmax | non → softmax gardé | `ablation_m_ensemble_20261209_1936.log:6-8, 15-17, 24-26, 33-35, 42-44, 51-53, 60-62, 69-71` |

### 1.7 Anciennes mesures du 28/11 (panneau du 28/11, avant l'audit B3)
| variante | famille | protocole | (a) excédent/an (réplicat) | IR | (c) | source |
|---|---|---|---|---|---|---|
| complet (28/11) | scoreur | WF « entraînement » 85 mois, 2g (pas 12), moy. | +0,91 % (g0 +1,03, g1 +0,79) | 0,35 (0,40 ; 0,29) | — | `evaluation_walk_forward.csv:2,5` |
| sans_gnn (28/11) | scoreur, retire le GNN | idem | +1,27 % (g0 +1,86, g1 +0,68) | 0,37 (0,52 ; 0,22) | +0,36 pt/an ; IR +0,02 | `evaluation_walk_forward.csv:8,11` |
| complet / sans_gnn, stress 2020-02 → 06 (5 mois) | scoreur | 2g | complet +7,46 / +7,63 % ; sans_gnn +2,80 / +3,15 % | 2,95 / 5,95 ; 0,57 / 0,54 | — | `evaluation_walk_forward.csv:3,6,9,12` |
| complet, sans_tous_ajouts, sans_gnn, complet_blocs2 (ablation du 28/11, 3g) | scoreur | ancienne version de `ablation_sources.py`, qui mesurait **probablement sur la validation 2021-2022** (docstring, `scripts/ablation_sources.py:1-3`) | **non recopié** (période ≥ 2021 probable) | non recopié | — | `resultats/journaux/ablation_prioritaire.log`, `ablation_sources_3g*.log` |

Les lignes « validation » de `evaluation_walk_forward.csv` (28/11) ne sont pas recopiées : elles ne figurent pas dans
`plan/11` §9.

---

## 2. Références des PPO : scoreur seul (m = 1), règle fixe (`volatilite`), indice (réplicat). Excédent sur ^SP500TR.
Méthode de mes calculs (mois ≤ 2020-11 seulement ; un `assert` vérifie que le mois maximal est ≤ 2020-12) :
- 85 mois : `ecarts_mensuels_ppo_vs_scoreur.csv` (colonnes `r_*`, log-excédent mensuel, moyenne des 10 graines),
  excédent = moyenne × 12, IR = moyenne / écart-type × √12 ;
- « blocs v2 » : moyenne, sur les 8 blocs annuels, des colonnes `ir` et `excedent_an` de
  `final_scores_<scoreur>/ppo_v2_chef_lineaire_blocs.csv` (les références sont identiques dans tous les fichiers v2).

Script : `/private/tmp/claude-501/s/074356903681/scratchpad/agg.py`.

| variante | scoreur | 85 mois (2 blocs) : excédent, IR | bloc 2013-16 ; 2017-20 : excédent, IR | 8 blocs v2 : excédent, IR moyen | règle − scoreur seul (85 mois) | validation (lue une fois) | source |
|---|---|---|---|---|---|---|---|
| scoreur seul | L | +2,19 %, 1,02 | +1,64 %, 0,96 ; +2,80 %, 1,11 | +2,24 %, 1,230 | — | +0,58 %, IR 0,196 | `ecarts_mensuels…` ; `final_scores_L/ppo_reduit_blocs.csv` (`scoreur`) ; `validation_2021_2022.csv:2` |
| scoreur seul | S | +2,51 %, 1,09 | +1,38 %, 0,77 ; +3,74 %, 1,38 | +2,70 %, 1,349 | — | +0,46 %, 0,157 | idem ; `validation_2021_2022.csv:5` |
| scoreur seul | G | +1,84 %, 0,97 | +1,37 %, 0,81 ; +2,35 %, 1,13 | +1,77 %, 1,136 | — | +1,21 %, 0,439 | idem ; `validation_2021_2022.csv:8` |
| **règle fixe** (m = min(1, σ_cible/σ)) | L | +2,00 %, 1,07 | +1,51 %, 1,01 ; +2,55 %, 1,16 | +1,91 %, 1,177 | −0,19 pt/an ; IR +0,05 (v2 : −0,33 ; −0,053) | +0,13 %, 0,068 | idem (`volatilite`) ; `validation_2021_2022.csv:3` |
| règle fixe | S | +2,19 %, 1,14 | +1,30 %, 0,85 ; +3,16 %, 1,41 | +2,12 %, 1,258 | −0,32 ; +0,05 (v2 : −0,58 ; −0,091) | +0,07 %, 0,038 | `validation_2021_2022.csv:6` |
| règle fixe | G | +1,87 %, 1,15 | +1,26 %, 0,84 ; +2,54 %, 1,46 | +1,87 %, 1,310 | +0,03 ; +0,18 (v2 : +0,10 ; +0,174) | +0,33 %, 0,186 | `validation_2021_2022.csv:9` |
| indice (réplicat `w_idx`) | — | non mesuré sur 85 mois | +0,13 %, 0,40 ; −0,12 %, −0,25 | +0,01 %, 0,127 | — | +0,49 %, IR 1,386 (anomalie, H3) | `ppo_reduit_blocs.csv` (`indice`) ; `validation_2021_2022.csv:4` ; `plan/11:202-204` |

La règle fixe bat le scoreur seul en IR dans les 6 cas (2 blocs × 3 scoreurs), mais avec un excédent plus bas pour L et
S (`ppo_resultats_20261210.md:13`). En validation, elle n'est pas préférée (`plan/11:195`).

---

## 3. PPO réduit (10/12, 2 blocs exclus 2013-2016 / 2017-2020, purge 12 mois, 10 graines)

Critère écrit avant : battre la règle fixe **et** le scoreur seul en IR, sur les deux blocs, pour la majorité des
graines (`ppo_resultats_20261210.md:10-11`). Aucune variante ne l'atteint.

Lecture des colonnes :
- « 85 mois » vient de mon calcul sur `ecarts_mensuels_ppo_vs_scoreur.csv` (moyenne des 10 graines) ;
- « blocs » vient de `final_scores_<scoreur>/ppo_reduit[_<variante>]_blocs.csv` : médiane des 10 graines (excédent, IR)
  et nombre de graines qui battent les deux références en IR (mon recomptage, conforme aux fourchettes de `plan/11:77-82`) ;
- « m » est la moyenne de `m_moy` sur les 10 graines.

| variante | scoreur | (a) excédent/an PPO, IR (85 mois) | (b) PPO − scoreur seul : pt/an ; IR | (b) PPO − règle fixe : pt/an ; IR | 2013-16 : graines /10, exc. et IR médians, m | 2017-20 : graines /10, exc. et IR médians, m | part des mois > scoreur |
|---|---|---|---|---|---|---|---|
| base (m ∈ [0,2], c ≤ 100 %) | L | +0,85 %, 0,33 | −1,34 ; −0,68 | −1,15 ; −0,74 | 1/10, +2,05 %, 0,85, m 1,32 | 0/10, −0,30 %, −0,07, m 0,54 | 39 % |
| base | S | +0,93 %, 0,37 | −1,57 ; −0,72 | −1,26 ; −0,77 | 0/10, +1,65 %, 0,60, m 1,65 | 0/10, +0,14 %, 0,08, m 0,44 | 38 % |
| base | G | −0,88 %, −0,21 | −2,72 ; −1,18 | −2,76 ; −1,36 | 9/10, +2,04 %, 1,08, m 1,02 | 0/10, −4,03 %, −0,66, m 0,77 | 47 % |
| obs_reduite (vol, VIX, dispersion) | L | +1,58 %, 0,37 | −0,60 ; −0,65 | −0,42 ; −0,70 | 4/10, +2,42 %, 0,97, m 1,40 | 0/10, +0,72 %, 0,13, m 1,78 | 60 % |
| obs_reduite | S | +2,30 %, 0,50 | −0,20 ; −0,59 | **+0,12** ; −0,64 | 0/10, +1,92 %, 0,68, m 1,66 | 0/10, +2,89 %, 0,48, m 1,76 | 54 % |
| obs_reduite | G | +1,06 %, 0,44 | −0,77 ; −0,53 | −0,81 ; −0,71 | 1/10, +1,74 %, 0,71, m 1,54 | 0/10, +1,48 %, 0,81, m 1,03 | 52 % |
| sans_liq (m ∈ [0,5 ; 1,5]) | L | +1,63 %, 0,79 | −0,56 ; −0,23 | −0,37 ; −0,28 | 2/10, +1,88 %, 0,89, m 1,17 | 0/10, +1,31 %, 0,65, m 0,65 | 44 % |
| sans_liq | S | +1,70 %, 0,76 | −0,80 ; −0,33 | −0,49 ; −0,38 | 0/10, +1,48 %, 0,65, m 1,21 | 0/10, +1,80 %, 0,81, m 0,71 | 45 % |
| sans_liq | G | +1,79 %, 0,92 | −0,05 ; −0,05 | −0,09 ; −0,23 | 5/10, +1,32 %, 0,84, m 0,88 | 0/10, +2,48 %, 1,02, m 0,89 | 49 % |
| residuel (règle × (1 ± 0,3)) | L | +1,73 %, 0,97 | −0,45 ; −0,04 | −0,27 ; −0,10 | 3/10, +1,64 %, 0,98, m 0,96 | 0/10, +1,90 %, 0,91, m 0,68 | 41 % |
| residuel | S | +1,83 %, 0,95 | −0,67 ; −0,14 | −0,36 ; −0,19 | 0/10, +1,36 %, 0,78, m 1,03 | 0/10, +2,31 %, 1,10, m 0,69 | 41 % |
| residuel | G | +1,57 %, 1,00 | −0,27 ; **+0,02** | −0,30 ; −0,16 | 1/10, +1,11 %, 0,77, m 0,84 | 0/10, +2,04 %, 1,21, m 0,74 | 41 % |
| libre (m ∈ [−1,4], dim 64) | L | +1,03 %, 0,34 | −1,15 ; −0,68 | −0,97 ; −0,73 | 0/10, +2,97 %, 0,83, m 2,51 | 0/10, −1,01 %, −0,42, m −0,24 | 48 % |
| libre | S | +0,12 %, 0,03 | −2,39 ; −1,06 | −2,07 ; −1,10 | 0/10, +1,62 %, 0,40, m 3,30 | 0/10, −1,39 %, −0,46, m −0,24 | 46 % |
| libre | G | −0,13 %, −0,03 | −1,96 ; −1,00 | −2,00 ; −1,18 | 0/10, +2,11 %, 0,46, m 3,06 | 0/10, −1,84 %, −0,42, m 0,89 | 47 % |
| libre_long (24 mois, 600 itér.) | L | −3,23 %, −0,43 | −5,42 ; −1,44 | −5,23 ; −1,50 | 0/10, +3,09 %, 0,85, m 2,67 | 0/10, −9,88 %, −0,96, m −0,34 | 40 % |
| libre_long | S | −4,36 %, −0,54 | −6,87 ; −1,63 | −6,55 ; −1,67 | 0/10, +1,71 %, 0,43, m 3,13 | 0/10, −10,77 %, −1,02, m −0,30 | 40 % |
| libre_long | G | −1,04 %, −0,19 | −2,87 ; −1,16 | −2,91 ; −1,34 | 1/10, +1,94 %, 0,42, m 3,10 | 0/10, −3,45 %, −0,55, m 0,87 | 45 % |

Contrôle : les écarts « PPO − scoreur » recalculés reproduisent `plan/11:136-138`. Exemples : residuel L −0,45 ≈ −0,5 ;
libre_long S −6,87 ≈ −6,9 ; sans_liq G −0,05 ≈ 0,0.

Hybrides 1 à 4 de `plan/11:147-150` : envisagés, **jamais lancés** ; non mesurés.

---

## 4. PPO v2 (nuit du 10 au 11/12, 8 blocs annuels 2013-2020, purge 3 mois, 10 graines)

Critère écrit avant : « bloc gagné » = le PPO médian bat la règle fixe **et** le scoreur seul (IR). Une variante est
retenue si elle gagne ≥ 5/8 blocs **et** si la borne basse de l'IC80 bootstrap de l'écart d'IR à la règle est > 0
(`plan/11:90`). Aucune variante n'est retenue.

Lecture des colonnes :
- blocs, écart à la règle et IC80 viennent de `final_scores_<scoreur>/ppo_v2_<variante>_resume.csv`
  (lignes `ppo_median` et `ensemble`) ;
- « IR moy. » et les écarts d'IR sont des moyennes des 8 IR annuels de `_blocs.csv` (médiane des 10 graines).
  Cette mesure n'est pas comparable à l'IR sur 85 mois des sections 1 à 3 (les IR annuels sont plus élevés) ;
- les colonnes `excedent_an` n'existent que pour B et C. Pour les 6 autres variantes, l'excédent est **non mesuré**
  (`_blocs.csv` sans cette colonne, pas de série mensuelle v2).

| variante | scoreur | blocs gagnés /8 (médiane ; ensemble) | écart d'IR à la règle ; IC80 bas | IR moy. 8 blocs | (b) PPO − scoreur seul : IR ; pt/an | (b) PPO − règle : IR ; pt/an | (a) excédent/an (S&P TR, moy. 8 blocs) | verdict |
|---|---|---|---|---|---|---|---|---|
| P1 ancre_norm | L | 2 ; 2 | −0,011 ; −0,055 | 1,166 | −0,064 ; non mesuré | −0,011 ; non mesuré | non mesuré | non |
| P1 ancre_norm | S | 1 ; 1 | −0,021 ; −0,058 | 1,237 | −0,111 ; n.m. | −0,021 ; n.m. | n.m. | non |
| P1 ancre_norm | G | 2 ; 2 | −0,022 ; −0,043 | 1,288 | +0,152 ; n.m. | −0,022 ; n.m. | n.m. | non |
| P2 trois_niveaux | L | 2 ; 2 | −0,018 ; −0,103 | 1,159 | −0,071 ; n.m. | −0,018 ; n.m. | n.m. | non |
| P2 trois_niveaux | S | 1 ; 1 | −0,003 ; −0,064 | 1,255 | −0,094 ; n.m. | −0,003 ; n.m. | n.m. | non |
| P2 trois_niveaux | G | 3 ; 3 | −0,112 ; −0,262 | 1,198 | +0,063 ; n.m. | −0,112 ; n.m. | n.m. | non (le pire de la v2) |
| P3 cusum (sans RL, règle + alerte) | L | 0 | −0,012 ; −0,025 | 1,165 | −0,065 ; −0,35 | −0,012 ; −0,02 | +1,89 % | non |
| P3 cusum | S | 0 | −0,018 ; −0,036 | 1,240 | −0,109 ; −0,61 | −0,018 ; −0,03 | +2,09 % | non |
| P3 cusum | G | 0 | −0,040 ; −0,080 | 1,270 | +0,134 ; +0,04 | −0,040 ; −0,06 | +1,81 % | non |
| P4 bruite_perturbe | L | 2 ; 2 | −0,001 ; −0,035 | 1,176 | −0,054 ; n.m. | −0,001 ; n.m. | n.m. | non |
| P4 bruite_perturbe | S | 1 ; 1 | −0,014 ; −0,039 | 1,244 | −0,104 ; n.m. | −0,014 ; n.m. | n.m. | non |
| P4 bruite_perturbe | G | 3 ; 3 | −0,004 ; −0,018 | 1,306 | +0,170 ; n.m. | −0,004 ; n.m. | n.m. | non |
| A rupture_residuel | L | 2 ; 2 | −0,004 ; −0,040 | 1,173 | −0,057 ; n.m. | −0,004 ; n.m. | n.m. | non |
| A rupture_residuel | S | 1 ; 2 | −0,020 ; −0,049 | 1,238 | −0,110 ; n.m. | −0,020 ; n.m. | n.m. | non |
| A rupture_residuel | G | 3 ; 3 | −0,005 ; −0,022 | 1,305 | +0,169 ; n.m. | −0,005 ; n.m. | n.m. | non |
| A+dd rupture_dd | L | 2 ; 2 | −0,017 ; −0,055 | 1,160 | −0,070 ; n.m. | −0,017 ; n.m. | n.m. | non |
| A+dd rupture_dd | S | 1 ; 1 | −0,029 ; −0,059 | 1,229 | −0,120 ; n.m. | −0,029 ; n.m. | n.m. | non |
| A+dd rupture_dd | G | 3 ; 3 | −0,010 ; −0,033 | 1,300 | +0,164 ; n.m. | −0,010 ; n.m. | n.m. | non |
| B chef_lineaire | L | 2 ; 2 | −0,010 ; −0,022 | 1,167 | −0,063 ; −0,33 | −0,010 ; +0,01 | +1,92 % (ensemble +1,91) | non |
| B chef_lineaire | S | 1 ; 1 | −0,012 ; −0,024 | 1,246 | −0,103 ; −0,57 | −0,012 ; +0,01 | +2,14 % (ens. +2,14) | non |
| **B chef_lineaire** | **G** | **5 ; 5** | **+0,003 ; −0,002** (ens. +0,003 ; −0,002) | 1,313 | +0,177 ; **+0,13** | +0,003 ; +0,03 | **+1,90 %** (ens. +1,90) | non retenu de justesse ; validation (lue une fois) : médiane +0,29 %, IR 0,168 ; ensemble +0,29 %, 0,169 (`validation_2021_2022.csv:11-12`) |
| C ens_abstention | L | 2 ; 2 | −0,001 ; −0,033 | 1,177 | −0,054 ; −0,26 | −0,001 ; +0,08 | +1,98 % (ens. +1,98) | non |
| C ens_abstention | S | 2 ; 2 | −0,016 ; −0,042 | 1,242 | −0,106 ; −0,49 | −0,016 ; +0,09 | +2,21 % (ens. +2,21) | non |
| C ens_abstention | G | 4 ; 3 | −0,002 ; −0,019 | 1,308 | +0,172 ; +0,21 | −0,002 ; +0,11 | +1,98 % (ens. +1,98) | non |

Sources : `final_scores_m_d32_lin50_sans_voisins/`, `final_scores_m_d32_sans_voisins/` et `final_scores_m_gnn_d32_lin50/`
(`ppo_v2_*_resume.csv`, `ppo_v2_*_blocs.csv`) ; `plan/11:95-109` (mêmes blocs gagnés et écarts ; gains B et C
identiques à mes moyennes).

Différence de protocole avec la section 3 : les références « scoreur seul » de la v2 (moyenne des 8 blocs) valent +2,24 /
+2,70 / +1,77 %, contre +2,19 / +2,51 / +1,84 % sur 85 mois en 2 blocs.

Autres PPO :
- **PPO complet** (`ig/ppo.py`, politique GNN, 09/12) : une seule itération, test de fumée (`ppo_hist.json`,
  `politique_1iter.pt`, `trace.npz`) ; **non mesuré**.
- Banc d'essai E4 (30/11, PPO 1 itération) : non mesuré.

---

## 5. Décompte

- **Scoreurs mesurés : 22**. complet, sans_gnn, sans_tous_ajouts, complet_blocs2, sans_gnn_d32, sans_gnn_f120,
  complet_d32, m_rang, m_mixte, m_rang_reg, m_rang_f120, m_rang_reg_f120, m_lineaire_rang, m_mixte_rot, m_ir_h136,
  m_d32_decroiss, m_d32_lin50, m_d32_sans_voisins, m_d32_sans_retour_saison, m_d32_lin50_sans_voisins,
  m_d32_lin50_decroiss, m_gnn_d32_lin50. S'y ajoutent les 2 mesures du 28/11 (complet, sans_gnn).
- **Portefeuille : 5**. Additif κ, ens_hetero (2 versions), neutralité, ens_hetero + neutre, lissage.
- **Références : 3**. Règle fixe, scoreur seul (m = 1), indice (réplicat).
- **PPO réduit : 6 variantes × 3 scoreurs = 18 cas**.
- **PPO v2 : 8 variantes × 3 scoreurs = 24 cas**, plus la méthode « ensemble ».
- **Définis mais non mesurés** : PPO complet, hybrides 1-4, sans_<source> (F2), l50_sans_<source>, m_gnn_rang (×3).

Total : **46 variantes distinctes mesurées** (22 + 2 + 5 + 3 + 6 + 8), soit environ 90 lignes de résultats avec les
déclinaisons par scoreur, plus environ 8 variantes définies mais jamais mesurées.

## 6. Constats

1. **Aucun PPO ne bat la règle fixe selon le critère écrit avant.**
   - PPO réduit : 0/10 graines sur 2017-2020 dans les 18 cas, et toujours sous le scoreur seul sur 85 mois
     (de −0,05 à −6,87 pt/an).
   - PPO v2 : le seul 5/8 est B sur G, avec un IC80 bas de −0,002 ; en validation (lue une fois), B reste sous la règle.
2. **Le GNN est en dessous en moyenne, mais il porte les seuls signaux favorables.**
   - En dessous : ablation à 30g, m_d32_lin50 − G = +0,56 pt/an et +0,18 IR.
   - Sur G, les variantes v2 battent le scoreur seul en IR annuel (+0,06 à +0,18), et B/C le battent en gain
     (+0,13 / +0,21 pt/an).
   - G a le meilleur IR de validation (0,439, lue une fois).
3. **Retirer les voisins aide un peu, retirer retour_saison nuit.** Les variantes « sans source » mesurées :
   - voisins : +0,41 pt/an (L contre m_d32_lin50, 30g) et +0,05 pt/an (S contre sans_gnn_d32, 30g) ;
   - retour_saison : −0,57 pt/an et −0,31 IR (3g).

   L'ablation source par source (F2, SOURCES_L50) n'a **jamais été lancée** sur le panneau actuel.
4. **Les excédents des scoreurs et ceux des PPO n'ont pas la même référence.** Scoreurs : le réplicat `w_idx`.
   PPO, règle et validation : le S&P 500 total. Sur 2013-2020, l'écart reste dans ±0,13 pt/an. En validation, le
   réplicat fait +0,49 %/an : le défaut de flottant corrigé le 11/12 touche donc les deux familles, différemment.
5. **3 graines ne suffisent pas, et la validation a fortement reculé.**
   - Le même m_d32_lin50 mesure IR 0,88 (ancien panneau, 3g), 0,99 (nouveau, 3g) puis 1,08 (30g), avec des IR
     par graine de 0,06 à 1,5.
   - En validation (lue une fois), l'IR des scoreurs passe de 1,21 / 1,13 / 0,91 à 0,20 / 0,16 / 0,44 ;
     les trois sont jugés FRAGILES.
