# 03 — Poids donnés par rapport au S&P 500 et explication des choix (2013-2020)

Rédigé le 11/12/2026. **Mois d'entraînement seulement** : 85 mois de décision, de 2013-06 à 2020-11 (mois tenus de 2013-07
à 2020-12). Les mois de stress (décisions 2020-01 à 2020-05) sont exclus. Aucun mois de 2021 ou plus n'a été lu
(un `assert` le vérifie dans les scripts). Rien n'a été entraîné.

**Sources et calculs**
- Script principal : `/private/tmp/claude-501/s/074356903681/scratchpad/poids_decisions.py`. Sortie complète :
  `/private/tmp/claude-501/s/074356903681/scratchpad/sortie.txt`. Le second script donne les grands paris par année :
  `/private/tmp/claude-501/s/074356903681/scratchpad/paris_par_annee.py`.
- Panneau d'**avant** la correction du flottant (celui qui a servi à entraîner les modèles) :
  `donnees/derive/sauvegarde_20261211_avant_flottant/panneau.npz` et `panneau_meta.json`. On en tire `w_idx`, `dispo`,
  `ret`, `bench`, `spread`, `cap`, `ctx`, le secteur FF49, ainsi que les colonnes de X `beta_12m`, `vol_12m`, `mom_12_1` et
  `taille`. Chacune de ces colonnes est renseignée pour 100 % des membres.
- Notes des trois scoreurs : `donnees/derive/scores_m_gnn_d32_lin50.npz` (GNN), `scores_m_d32_lin50_sans_voisins.npz` (L)
  et `scores_m_d32_sans_voisins.npz` (S). La note utilisée est la combinaison des 30 graines.
- Poids : `ig.ppo_reduit.poids`, soit w = softmax(log w_idx + m·note) × (1 − c) sur les membres disponibles. Le scoreur
  seul correspond à m = 1. La règle fixe applique m = min(1, σ_cible/vol_sp_1m), avec un σ_cible calculé pour chaque bloc
  annuel selon le protocole PPO v2 (purge de 3 mois). Le poids de l'indice est w_idx renormalisé sur les membres
  disponibles. Tous les poids étudiés ici sont les poids **cibles**, avant exécution.
- Rendements : `ig.ppo_v2.derouler`, avec le même exécuteur que le cloud (frais de spread, ordre minimal). **Contrôle de
  reproduction** : la règle fixe et le scoreur seul recalculés ici redonnent l'excédent annuel des 48 cellules
  bloc × méthode des fichiers `final_*/ppo_v2_chef_lineaire_blocs.csv`, avec un écart maximal de 2,3e-9.
- PPO **B chef_lineaire (GNN)** : les 10 politiques finales `final_scores_m_gnn_d32_lin50/ppo_v2_chef_lineaire_g*.pt` sont
  relues telles quelles, sans réentraînement. Leur décision est celle de l'« ensemble » du protocole : médiane des 10
  graines, ou retour à la règle si elles divergent. ⚠ Ces politiques ont été entraînées sur **les 85 mois**. Leurs
  décisions mensuelles sont donc **dans l'échantillon**. Les décisions hors échantillon par bloc n'ont pas été
  sauvegardées ; seules leurs moyennes annuelles `m_moy` le sont (table B4).
- **Variante perdante de contraste** : PPO réduit `libre_long` sur GNN, c'est-à-dire la pire variante (plan/11 §4). Ses
  décisions m et c sont lues pour chaque mois et chaque graine **hors échantillon** (2 blocs) dans
  `final_scores_m_gnn_d32_lin50/ppo_reduit_libre_long_mois.csv`. Ses poids sont la moyenne des poids des 10 graines.

Annexes, toutes dans ce dossier :

| fichier | contenu |
|---|---|
| `03a_poids_resume_mensuel.csv` | part active, nombre effectif de titres, poids des 10 premiers titres, m et c, par méthode et par mois |
| `03a2_part_active_par_annee.csv` | part active moyenne par année |
| `03b_titres_sur_sous_ponderes.csv` | 20 titres les plus surpondérés et 20 les plus sous-pondérés, par méthode |
| `03c_secteurs.csv` | écart de poids moyen par secteur FF49 |
| `03d_deciles.csv` | écart de poids par décile de capitalisation, de bêta, de volatilité et de momentum |
| `03e_expositions_actives.csv` | Σ(w − w_idx)·z, en écarts-types de coupe |
| `03f_exemples_mois.csv` | 3 mois × 15 titres |
| `03g_ppo_B_decisions_mensuelles.csv` | observations, m, π et rendements de B, mois par mois |
| `03h_ppo_B_correlations.csv` | corrélations entre les décisions de B et les observations |
| `03i_ppo_B_regimes.csv` | gain ou perte de B face à la règle, par régime et par année |
| `03j_ppo_B_sensibilite.csv` | sensibilité de B à chaque observation (±1 é.-t.) |
| `03k_ppo_B_blocs_hors_echantillon.csv` | m moyen et gains par bloc, hors échantillon |
| `03l_libre_long_decisions_mensuelles.csv` | décisions mensuelles de libre_long |
| `03m_grands_paris_par_annee.csv` | écart de poids des 10 grands titres, par année |

---

## A. Poids face au S&P 500

### A1. Écart à l'indice et concentration (moyenne des 85 mois, `03a`)

| méthode | m moyen | c moyen | part active ½Σ\|w−w_idx\| | nombre effectif de titres 1/Σw² | poids des 10 premiers titres du modèle | poids que le modèle met sur les 10 premiers titres de l'indice |
|---|---|---|---|---|---|---|
| **indice** (w_idx) | — | — | 0 | **123,4** | **20,7 %** | 20,7 % |
| GNN, scoreur seul | 1 | 0 | 35,9 % | 76,6 | 27,5 % | 18,8 % |
| L (lin50 sans voisins) | 1 | 0 | 37,2 % | 74,4 | 28,2 % | 19,7 % |
| S (sans voisins) | 1 | 0 | 37,6 % | 72,0 | 28,9 % | 20,3 % |
| règle fixe (GNN) | 0,83 | 0 | 30,2 % | 85,2 | 26,0 % | 19,5 % |
| **B chef_lineaire (GNN)** | 0,87 | 0 | 31,3 % | 83,1 | 26,4 % | 19,5 % |
| libre_long (GNN), perdante | 2,09 | 13,9 % | 60,4 % | 58,3 | 33,7 % | 12,9 % |

Part active moyenne par année (`03a2`) :

| année | GNN | L | S | règle GNN | B GNN | libre_long |
|---|---|---|---|---|---|---|
| 2013 | 36,4 | 38,6 | 37,5 | 33,9 | 35,1 | 79,9 |
| 2014 | 36,4 | 38,9 | 38,6 | 32,8 | 34,3 | 69,2 |
| 2015 | 37,3 | 37,9 | 38,4 | 27,3 | 29,9 | 57,9 |
| 2016 | 36,9 | 36,7 | 37,7 | 31,6 | 31,9 | 53,8 |
| 2017 | 36,0 | 37,1 | 37,8 | 36,0 | **38,0** | 51,8 |
| 2018 | 36,1 | 37,3 | 37,5 | 26,5 | 27,0 | 66,3 |
| 2019 | 34,2 | 35,0 | 36,0 | 29,7 | 30,6 | 50,9 |
| 2020 | 33,0 | 36,3 | 36,9 | 19,5 | **19,1** | 63,0 |

Lecture :
- Le **scoreur seul** s'écarte toujours autant de l'indice : environ 36 % de part active, entre 30 et 42 % selon les mois.
  Il ne pèse qu'environ **75 titres effectifs, contre 123 pour l'indice**.
- Le portefeuille est plus concentré, mais pas sur les géants de l'indice. Ses 10 premières lignes pèsent 27-29 %, contre
  21 % pour l'indice. Pourtant, il met *moins* de poids que l'indice sur les 10 premiers titres de l'indice (18,8-20,3 %
  contre 20,7 %). Il concentre donc sur **quelques géants choisis**, Apple surtout, et allège les autres.
- La **règle fixe** et **B** réduisent le pari quand le marché s'agite : 2015, 2018 et 2020 (19 % de part active en 2020).
  B dépasse le scoreur seul en 2017 seulement (38,0 % contre 36,0 %), parce que son m vaut alors plus que 1.
- La perdante **libre_long** s'écarte deux fois plus de l'indice (60 % de part active, jusqu'à 98 % un mois donné) et garde
  jusqu'à 56 % de liquidités.

### A2. Titres sur- et sous-pondérés (écart moyen en points de %, moyenne des 85 mois, `03b`)

Pour un mois où le titre n'est pas membre, l'écart compte pour 0.

| | 10 premières surpondérations | 10 premières sous-pondérations |
|---|---|---|
| GNN | AAPL +2,52 ; DIS +0,87 ; HD +0,86 ; T +0,54 ; BLK +0,52 ; PFE +0,41 ; GILD +0,40 ; LOW +0,34 ; BMY +0,30 ; MS +0,28 | MSFT −1,14 ; BRK-B −0,85 ; XOM −0,84 ; CVX −0,69 ; IBM −0,42 ; JNJ −0,42 ; AMZN −0,38 ; JPM −0,38 ; WMT −0,38 ; MRK −0,30 |
| L | AAPL +3,28 ; HD +1,37 ; DIS +0,63 ; PFE +0,58 ; BLK +0,54 ; LOW +0,47 ; GILD +0,34 ; GLW +0,34 ; LMT +0,31 ; T +0,26 | XOM −0,95 ; MSFT −0,68 ; JNJ −0,64 ; CVX −0,64 ; KO −0,62 ; GOOGL −0,54 ; BRK-B −0,51 ; IBM −0,44 ; PEP −0,41 ; WMT −0,38 |
| S | AAPL +3,68 ; HD +1,37 ; DIS +0,67 ; PFE +0,56 ; BLK +0,48 ; LOW +0,47 ; GILD +0,38 ; LMT +0,33 ; GLW +0,32 ; ALL +0,27 | XOM −0,94 ; MSFT −0,71 ; JNJ −0,69 ; KO −0,62 ; CVX −0,61 ; BRK-B −0,58 ; IBM −0,43 ; V −0,43 ; PEP −0,43 ; GOOGL −0,40 |
| B (GNN) | AAPL +2,37 ; DIS +0,76 ; HD +0,69 ; BLK +0,45 ; T +0,44 ; PFE +0,34 ; GILD +0,31 ; LOW +0,28 ; MS +0,26 ; BMY +0,26 | MSFT −0,91 ; XOM −0,77 ; BRK-B −0,74 ; CVX −0,65 ; IBM −0,39 ; JNJ −0,36 ; JPM −0,33 ; WMT −0,33 ; AMZN −0,26 ; MRK −0,26 |
| libre_long | AAPL +1,76 ; HD +1,51 ; T +1,32 ; DIS +1,04 ; BLK +0,81 ; VIAB +0,72 ; GILD +0,70 ; AMP +0,68 ; LLL +0,60 ; HPQ +0,58 | MSFT −1,80 ; GOOGL −1,31 ; AMZN −1,26 ; XOM −1,15 ; BRK-B −1,09 ; JNJ −1,01 ; JPM −0,68 ; CVX −0,62 ; VZ −0,62 ; MRK −0,59 |

Les grands paris changent avec les années (`03m`, écart en points de %) :

| titre (scoreur) | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|---|---|---|---|
| AAPL (GNN) | −1,20 | +4,88 | +0,59 | +2,58 | +2,07 | +2,54 | +3,70 | +4,36 |
| AAPL (S) | −1,92 | +4,74 | +0,33 | +1,13 | +3,69 | +3,59 | **+9,03** | **+9,34** |
| MSFT (GNN) | −0,52 | −0,21 | −0,77 | −1,52 | −1,51 | −1,48 | −0,91 | −2,69 |
| XOM (GNN) | −1,09 | −1,57 | −1,38 | −1,26 | −0,11 | −0,15 | −0,73 | −0,32 |
| BRK-B (GNN) | −1,01 | −1,13 | −1,04 | −0,80 | −0,57 | −0,91 | −0,69 | −0,63 |
| AMZN (GNN) | −0,44 | −0,51 | −0,67 | −0,59 | +0,69 | −0,37 | +0,28 | −2,54 |
| HD (S) | +0,86 | +0,13 | +0,33 | +0,90 | +1,15 | +3,38 | +1,54 | +3,52 |

Les trois scoreurs font **les mêmes grands paris** : Apple, Home Depot, Disney, Lowe's, BlackRock et la pharmacie sont
surpondérés ; Microsoft, Berkshire, Exxon, Chevron, J&J, IBM et Coca-Cola sont sous-pondérés. Les deux variantes sans
voisins (L, S) poussent plus loin le pari sur Apple, jusqu'à +9 points en 2019-2020.

### A3. Secteurs FF49 (écart moyen en points, `03c`)

Les libellés sont ceux du panneau. Dans cette classification, DIS et T sont rangés en « Télécommunications ».

| | plus sous-pondérés | plus surpondérés |
|---|---|---|
| GNN | Pétrole et gaz −2,20 ; Services aux collectivités −1,94 ; Transport −0,64 ; Banques −0,59 | Ordinateurs +2,49 ; Télécommunications +1,93 ; Services financiers +1,26 ; Pharmacie +0,64 |
| L | Services aux collectivités −1,80 ; Pétrole et gaz −1,78 ; Banques −1,09 ; Consommation non durable −0,98 | Ordinateurs +3,13 ; Télécommunications +1,93 ; Commerce de détail +1,32 ; Services financiers +1,07 |
| S | Pétrole et gaz −1,87 ; Services aux collectivités −1,82 ; Banques −1,16 ; Consommation non durable −1,03 | Ordinateurs +3,64 ; Télécommunications +1,80 ; Commerce de détail +1,46 ; Services financiers +0,79 |
| B (GNN) | Pétrole et gaz −2,01 ; Services aux collectivités −1,70 ; Transport −0,57 ; Banques −0,48 | Ordinateurs +2,33 ; Télécommunications +1,81 ; Services financiers +1,14 ; Pharmacie +0,47 |
| libre_long | Pétrole et gaz −3,18 ; Banques −3,01 ; Logiciels −2,76 ; Services aux collectivités −2,20 | Télécommunications +3,27 ; Ordinateurs +1,99 ; Services financiers +1,05 |

### A4. Taille, bêta, volatilité, momentum (`03d`, `03e`)

Les déciles sont calculés chaque mois parmi les membres disponibles (1 = plus petit ou plus bas). La valeur est la somme
des écarts de poids du décile, en points.

| décile | cap. GNN | cap. S | bêta GNN | bêta S | vol. 12 m GNN | vol. 12 m S | mom. 12-1 GNN | mom. 12-1 S |
|---|---|---|---|---|---|---|---|---|
| 1 | +0,50 | +0,57 | −1,80 | −2,61 | **−2,61** | **−3,87** | −0,42 | −0,59 |
| 2 | +0,54 | +0,55 | −0,15 | −1,00 | −0,08 | −0,32 | −0,54 | −0,91 |
| 3 | +0,45 | +0,46 | −0,02 | +0,09 | −0,13 | +0,24 | −0,45 | −0,65 |
| 4 | +0,05 | +0,06 | +0,32 | +0,18 | −0,21 | +0,21 | −0,89 | −0,62 |
| 5 | +0,20 | +0,10 | +0,29 | +0,54 | +0,31 | +0,72 | −0,44 | −0,26 |
| 6 | +0,41 | +0,56 | −0,22 | +0,39 | +0,44 | +0,33 | −0,19 | −0,26 |
| 7 | +0,63 | +1,26 | +0,41 | +0,71 | +1,06 | +1,15 | +0,12 | −0,02 |
| 8 | −0,17 | +0,12 | +0,60 | +0,72 | +1,15 | +1,52 | +0,69 | +0,81 |
| 9 | +0,12 | +0,03 | +0,23 | +0,06 | +0,17 | +0,15 | +0,99 | +1,22 |
| 10 | **−2,73** | **−3,70** | +0,34 | +0,90 | −0,10 | −0,13 | +1,12 | +1,27 |

Exposition active Σ(w − w_idx)·z, en écarts-types de coupe :

| | GNN | L | S | règle GNN | B GNN | libre_long |
|---|---|---|---|---|---|---|
| taille (log cap.) | −0,069 | −0,078 | −0,059 | −0,051 | −0,054 | **−0,388** |
| bêta 12 m | +0,042 | +0,061 | +0,075 | +0,043 | +0,045 | +0,030 |
| volatilité 12 m | +0,062 | +0,072 | +0,082 | +0,058 | +0,061 | +0,148 |
| momentum 12-1 | +0,057 | +0,061 | +0,071 | +0,055 | +0,059 | +0,070 |

Les trois scoreurs se ressemblent :
- **moins de mégacapitalisations**, en dehors des géants choisis : −2,7 à −4,2 points sur le décile 10 ;
- **moins de titres très peu volatils** : −2,6 à −3,9 points sur le décile 1 de volatilité. Ce sont les services aux
  collectivités, le pétrole et la consommation courante ;
- **plus de titres en hausse sur 12 mois** : +1 à +1,3 point sur chacun des déciles 9 et 10 du momentum ;
- un **bêta un peu plus élevé**.

Ces biais vont dans le même sens que l'hypothèse H1 du plan/11 §9 (taille −, bêta +), avec une amplitude plus faible sur
2013-2020 : taille −0,06 à −0,08 é.-t., bêta +0,04 à +0,08. La règle et B gardent les mêmes biais, en un peu plus
faibles. libre_long les grossit fortement : taille −0,39 é.-t.

### A5. Trois mois contrastés (15 plus gros écarts du GNN, `03f` : tables complètes avec toutes les méthodes)

La contribution du titre est calculée ainsi : (w_GNN − w_idx) × (rendement du titre − S&P), en points de base (pb).

**Calme, mois tenu 2017-06** (vol_sp_1m 0,24 ; m de la règle 1,00 ; m de B 1,05 ; m de libre_long −1,0).

| titre | indice % | GNN % | B % | S % | rendement du mois % | contribution GNN (pb) |
|---|---|---|---|---|---|---|
| GOOGL | 2,78 | 5,70 | 5,81 | 4,09 | −5,8 | −19,5 |
| AAPL | 3,88 | 1,23 | 1,14 | 1,45 | −5,4 | +16,6 |
| META | 1,45 | 4,03 | 4,18 | 4,15 | 0,0 | −2,3 |
| DIS | 0,83 | 3,28 | 3,46 | 3,41 | −0,9 | −4,3 |
| XOM | 1,59 | 0,61 | 0,57 | 0,59 | +0,5 | +0,3 |
| JPM | 1,43 | 0,45 | 0,42 | 0,49 | +11,6 | −10,5 |
| WFC | 1,25 | 0,40 | 0,37 | 0,42 | +8,3 | −6,3 |
| GILD | 0,39 | 1,15 | 1,19 | 1,20 | +10,3 | +7,1 |

Ce mois-là, le GNN pariait sur Alphabet, Meta et Disney, et contre Apple et les banques. Résultat du mois : −0,13 % pour le
GNN, +0,06 % pour S. B a légèrement amplifié le pari (m 1,05), ce qui le met à −0,14 %. libre_long, à m négatif, avait
retourné le pari (GOOGL 0,14 % au lieu de 2,78 %) et fait −0,68 %.

**Choc, mois tenu 2018-12** (vol_sp_1m 0,58 ; m de la règle 0,56 ; m de B 0,55 ; m de libre_long 2,6).

| titre | indice % | GNN % | B % | S % | rendement % | contribution GNN (pb) |
|---|---|---|---|---|---|---|
| HD | 0,91 | 4,46 | 2,38 | 5,76 | −7,4 | +16,1 |
| DIS | 0,79 | 3,90 | 2,08 | 4,05 | −6,6 | +16,5 |
| AAPL | 3,78 | 1,22 | 2,25 | 1,35 | −16,0 | +10,5 |
| PM | 0,60 | 2,55 | 1,45 | 1,32 | −22,4 | −20,5 |
| MSFT | 3,75 | 1,87 | 2,83 | 1,95 | −11,9 | −0,1 |
| AMZN | 3,01 | 1,33 | 2,13 | 1,23 | −17,2 | +8,8 |

Le GNN a joué la défense : peu de grandes valeurs technologiques (AAPL, AMZN, GOOGL, MSFT) et beaucoup de grandes valeurs
de consommation et de santé (HD, DIS, MCD, MDT, AMGN). Résultat : +0,38 %. La règle et B ont **divisé la part active
par deux** (de 37,6 % à 20 %) et n'ont gagné que +0,17 / +0,16 %. libre_long, à m 2,6, a fait +0,98 %.

**Reprise, mois tenu 2020-08** (vol_sp_1m 0,42 ; m de la règle 0,75 ; m de B 0,75).

| titre | indice % | GNN % | B % | S % | rendement % | contribution GNN (pb) |
|---|---|---|---|---|---|---|
| AAPL | 7,00 | **16,86** | 14,40 | **20,55** | +22,9 | **+158,1** |
| AMZN | 5,00 | 1,68 | 2,34 | 1,79 | +9,7 | −9,4 |
| MSFT | 5,90 | 4,46 | 5,09 | 4,17 | +6,9 | 0,0 |
| CSCO | 0,76 | 1,83 | 1,56 | 2,43 | −10,9 | −19,1 |

Un seul titre fait le mois : Apple pèse 17 à 21 % du portefeuille, contre 7 % dans l'indice. Résultat : +1,57 % pour le
GNN, +1,87 % pour S, +1,21 % pour la règle et B. libre_long fait −0,83 %.

---

## B. Décisions du PPO B chef_lineaire (GNN)

**Ce que B peut décider** : m = m_règle × (0,6·π_prudent + 1·π_règle + 1,3·π_agressif). Ici, π_règle est la probabilité de garder la
règle (multiplicateur 1). Les trois probabilités π sortent d'un chef **linéaire** à 5 entrées : z(vol_sp_1m), z(vix), z(dispersion_1m), CUSUM S/h et alerte CUSUM.
- B n'a **pas de liquidités** (c = 0 dans PPO v2).
- B n'a **pas d'abstention** propre. La seule est celle de l'ensemble : retour à la règle si les graines divergent de plus
  de 15 %. Elle ne s'est jamais déclenchée sur ces 85 mois : l'écart maximal entre graines est de 0,052 sur m, pour une
  médiane de 0,013.

### B1. Valeurs mensuelles (`03g`, dans l'échantillon)

- Multiplicateur m_B/m_règle : moyenne **1,021**, de **0,937** à **1,087** (écart-type 0,038). π_prudent vaut 0,078 en
  moyenne (0,04 à 0,18) ; π_agressif vaut 0,173 (0,02 à 0,34).
- m de la règle : moyenne 0,84 (0,34 à 1). m de B : 0,87 (0,32 à 1,09).
- Par année, m_règle → m_B (multiplicateur) :
  - 2013 : 0,92 → 0,96 (×1,04)
  - 2014 : 0,89 → 0,93 (×1,04)
  - 2015 : 0,77 → 0,77 (×1,00)
  - 2016 : 0,85 → 0,86 (×1,01)
  - 2017 : 1,00 → 1,06 (×1,06)
  - 2018 : 0,74 → 0,76 (×1,01)
  - 2019 : 0,88 → 0,90 (×1,02)
  - 2020 : 0,61 → 0,59 (×0,96)
- **Hors échantillon** (fichiers du cloud, `03k`), le m moyen de B suit la même forme. En 2017 il vaut 1,02, contre 1,00
  pour la règle ; en 2020, 0,56 contre 0,60.
- Alerte CUSUM : 1 mois sur 85 seulement (décision 2018-12, m 0,37 → 0,35), parce que le CUSUM repart de 0 à chaque bloc.

### B2. Corrélation des décisions avec les observations (Spearman, `03h`)

| observation | multiplicateur de B | m de B | m de la règle |
|---|---|---|---|
| z(vol_sp_1m) | **−0,82** | −0,92 | −0,93 |
| z(vix) | −0,82 | −0,79 | −0,69 |
| z(dispersion_1m) | −0,72 | −0,51 | −0,32 |
| CUSUM S/h | −0,76 | −0,72 | −0,70 |
| alerte CUSUM | −0,16 | −0,18 | −0,20 |
| perte du S&P depuis son sommet (causale) | +0,63 | +0,65 | +0,63 |
| S&P sur 12 mois | +0,60 | +0,57 | +0,46 |
| écart de crédit | −0,47 | −0,46 | −0,37 |
| dispersion des notes = accord des graines | +0,20 | +0,12 | +0,09 |

Note : la dispersion des notes (σ de la note combinée) et l'accord des graines (corrélation moyenne de chaque graine avec
la note combinée) sont égales à 1e-12 près. Ce n'est pas un bug : chaque graine est standardisée, donc la corrélation
moyenne avec la moyenne vaut l'écart-type de la moyenne. Plus les graines sont d'accord, plus la note combinée est
dispersée. B ne reçoit pas cette information. Seules la volatilité, le VIX et la dispersion du marché le guident, et les
autres corrélations ne font que refléter celles-ci.

### B3. Gagné ou perdu quand B s'éloigne de la règle (même normalisation, `03i`, ⚠ dans l'échantillon)

Δ = log-excédent net de B − celui de la règle. La somme est donnée en points sur les mois du groupe.

| groupe | mois | multiplicateur moyen | somme de Δ (pts) | part des mois gagnés |
|---|---|---|---|---|
| marché calme (vol_sp_1m ≤ 0,265) | 29 | 1,052 | +0,21 | 48 % |
| marché moyen | 28 | 1,027 | +0,30 | 71 % |
| marché agité (vol_sp_1m > 0,395) | 28 | 0,983 | −0,00 | 54 % |
| B plus agressif que la règle | 59 | 1,042 | +0,53 | 56 % |
| B plus prudent que la règle | 22 | 0,968 | −0,03 | 55 % |
| **total 85 mois** | 85 | 1,021 | **+0,51** (≈ +0,07 pt/an) | — |

Par année : 2013 +0,06 ; 2014 +0,07 ; 2015 +0,01 ; 2016 +0,07 ; 2017 **+0,21** ; 2018 +0,10 ; 2019 +0,02 ; 2020 **−0,04**.

### B4. Hors échantillon (8 blocs annuels, fichiers du cloud, `03k`)

| bloc | m de B (médiane des graines) | m de la règle | excédent de B (médiane) | excédent de la règle | excédent du scoreur seul |
|---|---|---|---|---|---|
| 2013 | 0,95 | 0,92 | +1,86 % | +1,78 % | +1,77 % |
| 2014 | 0,92 | 0,88 | +2,01 % | +1,92 % | +2,45 % |
| 2015 | 0,70 | 0,70 | −0,68 % | −0,68 % | −1,33 % |
| 2016 | 0,86 | 0,85 | +2,32 % | +2,27 % | +2,80 % |
| 2017 | 1,02 | 1,00 | +2,66 % | +2,58 % | +2,58 % |
| 2018 | 0,75 | 0,74 | +3,67 % | +3,60 % | +3,89 % |
| 2019 | 0,89 | 0,87 | +1,41 % | +1,40 % | +1,45 % |
| 2020 | 0,56 | 0,60 | +1,95 % | +2,09 % | +0,57 % |

Hors échantillon, on retrouve le même comportement. B devance la règle sur 7 blocs sur 8 : +0,04 à +0,09 point par an en
2013, 2014, 2016, 2017 et 2018 ; +0,01 en 2019 ; +0,004 en 2015, soit quasiment une égalité. Il perd en 2020 (−0,14), la
seule année où il est plus prudent que la règle. Le scoreur seul bat la règle
sur 4 blocs.

### B5. Sensibilité de la politique ENTRAÎNÉE (une observation à la fois, ±1 é.-t., 10 graines, `03j`)

Les paramètres sont sauvegardés : 18 paramètres pour le chef, dans les `.pt`. L'effet est calculé sur les vraies politiques,
mois par mois, puis moyenné.

| observation (+1 é.-t.) | effet sur le multiplicateur | effet sur m | graines de même signe | poids du chef (prudent / règle / agressif, moyenne des graines) |
|---|---|---|---|---|
| z(vol_sp_1m) | −0,018 | −0,016 | 10/10 | +0,21 / +0,03 / −0,25 |
| z(vix) | −0,018 | −0,016 | 10/10 | +0,17 / +0,06 / −0,25 |
| z(dispersion_1m) | −0,020 | −0,017 | 10/10 | +0,19 / +0,07 / −0,28 |
| CUSUM S/h (é.-t. 0,27) | +0,001 | +0,001 | 10/10 | −0,07 / +0,02 / +0,05 |
| alerte (é.-t. 0,11) | 0,000 | 0,000 | 7/10 | −0,02 / +0,02 / −0,00 |

- Biais moyens du chef : au point moyen, π = 0,08 (prudent) / 0,78 (règle) / 0,15 (agressif). B penche donc légèrement vers
  l'agressif quand rien ne bouge.
- **Comparaison** : la règle elle-même réagit à +1 é.-t. de vol_sp_1m par −0,153 sur m (σ_cible 0,3225). Le chef n'ajoute
  qu'environ **12 %** à cette réaction (−0,016 contre −0,153).
- Le CUSUM et l'alerte, ajoutés pour détecter les ruptures, n'ont presque aucun poids appris.

### B6. Contraste : la perdante libre_long (GNN, hors échantillon, `03l`)

- Son m ne suit **pas** la volatilité : Spearman +0,12 avec z(vol), −0,28 avec la dispersion du marché.
- Il suit surtout la **dispersion des notes** (+0,66). Ses liquidités c suivent la perte du S&P depuis son sommet (+0,26) et
  baissent quand les notes sont dispersées (−0,38).
- Résultat par année :

| année | m médian | c médian | Δ face à sa règle (somme, pts) |
|---|---|---|---|
| 2013 | 4,00 | 0,1 % | +0,61 |
| 2014 | 3,79 | 0,1 % | **+6,68** |
| 2015 | 3,22 | 0,2 % | −4,68 |
| 2016 | 2,36 | 0,1 % | −0,12 |
| 2017 | **−0,21** | 37,5 % | **−8,11** |
| 2018 | 3,14 | 0,9 % | +1,74 |
| 2019 | 0,38 | 31,3 % | −6,30 |
| 2020 | −0,44 | 56,3 % | −8,99 |

- Par régime de volatilité, la somme de Δ vaut −6,56 (calme), −3,09 (moyen) et −9,51 (agité). La perte vient de tous les
  régimes, pas d'un seul.
- La règle de libre_long est celle du PPO réduit : 2 blocs, purge de 12 mois. Le Δ est calculé avec le rendement médian
  des graines.

---

## C. Conclusion en langage simple

- **Le modèle parie** sur une poignée de grandes valeurs « gagnantes » : Apple surtout (jusqu'à 17-21 % du portefeuille
  en 2020, contre 7 % dans l'indice), Home Depot, Disney, Lowe's, BlackRock et la pharmacie. Il parie **contre** Microsoft,
  Berkshire, Exxon et Chevron, J&J, IBM, Coca-Cola et les services aux collectivités.
- En facteurs, cela donne **moins de mégacapitalisations** (en dehors des géants choisis), **moins de titres très
  défensifs** (pétrole, électricité, consommation courante), **plus de momentum** et **un bêta un peu plus élevé**.
- **Il fait ce pari parce que** sa note favorise les titres en tendance qui ne sont pas les plus gros, ni les plus calmes.
  C'est vrai pour les trois scoreurs, qui font quasiment les mêmes paris : le GNN un peu plus prudemment, les variantes
  « sans voisins » plus fort, surtout sur Apple. Le pari est concentré : environ 75 titres effectifs contre 123 pour
  l'indice. Le résultat d'un mois tient souvent à 1 à 3 titres : Apple fait +158 pb sur le seul mois d'août 2020.
- **La règle fixe et le PPO B réduisent le pari** quand la volatilité, le VIX ou la dispersion du marché montent, en le
  divisant par deux au choc de décembre 2018. **B l'augmente un peu** quand le marché est calme et en hausse : jusqu'à
  ×1,09 sur la règle et m > 1 en 2017.
- La règle fait l'essentiel du travail. Le chef ne fait que **courber** sa réaction : ±2 % sur m pour ±1 é.-t. de
  volatilité, contre ±15 % pour la règle. C'est pour cela que B ne se distingue de la règle que de quelques centièmes de
  point par an.
- À l'inverse, la variante perdante (libre_long) a appris à suivre la dispersion de ses propres notes au lieu du marché. Elle
  a parié **contre** le scoreur et gardé 30 à 56 % de liquidités en 2017, 2019 et 2020, ce qui lui a coûté 6 à 9 points
  sur chacune de ces années (6 mois seulement en 2020).

**Limites**
- Les décisions mensuelles de B viennent de politiques entraînées sur ces mêmes 85 mois (dans l'échantillon). Seules les
  moyennes annuelles hors échantillon (B4) les confirment.
- Les poids sont les poids cibles, avant ordre minimal et dérive.
- w_idx vient du panneau d'avant la correction du flottant, comme les modèles.
- Les écarts de poids sur les titres sont des moyennes de 85 mois : un pari peut changer de signe selon l'année (`03m`).
