# 04 — État de l'art LOCAL face aux 16 choix fragiles, à l'effondrement hors échantillon et au PPO inutile (partie 1 sur 3)

**Contenu de cette partie** : §0 (réponse courte), §1 (points 1 à 8 des 16 choix fragiles), §2 (effondrement hors échantillon), §3 (PPO). Les parties 2 et 3 couvriront les points 9 à 16, le GNN (§4), le portefeuille relatif à un indice (§5), le protocole (§6), les autres pistes (§7), le classement final (§8) et les références à chercher (§9).

**Ce que j'ai lu** : 01, 02, 03 du dossier `rapport_20261211`, `etat_art/NOTES_DE_LECTURE.md` en entier, `plan/07` et `plan/08`. Je n'ai PAS rouvert les PDF : les références « §, Tab., Fig. » viennent des notes de lecture du 11/11. Aucun numéro de page. Aucun chiffre ≥ 2023. Les chiffres 2021-2022 sont ceux de 01 et de la consigne.

Légende des sources (dans `/Users/gabrielmariebrisson/Documents/invest_graphe/etat_art/`) :
- AIPM = `00_modeles/AIPM_..._w33351.pdf`
- GKX = `01_prevision_valorisation/Gu_Kelly_Xiu_2020_...pdf`
- JKP = `01_prevision_valorisation/Jensen_Kelly_Pedersen_2023_...pdf`
- A&H = `02_liens_entreprises/Ali_Hirshleifer_2020_...pdf`
- DT = `04_rl_portefeuille/DeepTrader_Wang_et_al_AAAI21.pdf`
- Velay = `04_rl_portefeuille/Velay_robustesse_2306.10950.pdf`
- Dirichlet = `04_rl_portefeuille/Politiques_Dirichlet_2011.05381.pdf`
- HRT = `04_rl_portefeuille/HRT_Hierarchical_Reinforced_Trader_2410.14927.pdf`
- BlindTrade = `03_llm_finance/BlindTrade_2603.17692.pdf`
- DSR = `07_synthetique_mesure/Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio.pdf`
- PBO = `07_synthetique_mesure/Bailey_et_al_2017_Probability_Backtest_Overfitting.pdf`

---

## 0. Réponse courte

1. **Le corpus local ne contient aucune preuve forte qu'un levier précis fera mieux en prédiction.** Aucun papier ne traite un portefeuille long seul, mensuel, de mégacapitalisations, net de frais, avec ~85 mois d'apprentissage.
   - La meilleure référence (AIPM) donne au mieux 1,84 (méga) à 2,70 (grandes) de Sharpe, en long-short et sans frais.
   - Les gains classés « moyen » plus bas sont des paris raisonnés, pas des résultats établis.
2. **L'effondrement 1,2 → 0,2 s'explique en grande partie sans bug.** Trois effets sont chiffrés par la littérature locale (détail en §2) :
   - décote hors échantillon de −26 à −44 % de Sharpe après 2002 (AIPM Tab. 1), et −1/3 d'alpha après publication (JKP) ;
   - biais de sélection : on a retenu le meilleur de ~22 scoreurs (formule du DSR) ;
   - bruit : sur 24 mois, l'erreur type de l'IR vaut ≈ 0,7 (calcul maison).
3. **Le PPO n'a presque rien à apprendre** (détail en §3) :
   - la décision est exogène à l'état de marché : c'est un bandit contextuel à ~85 points ;
   - le « contrôle des frais » qui justifie le RL chez BlindTrade est quasi absent ici (frais ≈ 0,15 à 0,3 %/an, calcul maison) ;
   - le crash de 2020 est exclu de l'apprentissage, donc le gérant n'a jamais vu le cas où réduire m protège.

---

## 1. Les choix fragiles 1 à 8 du §6 de 02 (une réponse par point)

### #1 Perte = IR de fenêtre (≈ 60 observations effectives)

- **Sources** : AIPM §3.1 éq. 9 et §4.3 ; GKX §2-3 et Tab. 1 ; DT Tab. 3 ; Velay ; DSR.
- **Ce que disent les sources** :
  - AIPM entraîne un SDF par un objectif **quadratique** (MSRR : min E[(1−w'R)²]), sans pénalité. Fenêtres de 60 mois, 10 graines. Des fenêtres de 60, 120 et 360 mois donnent le même classement (Fig. 9). Ce n'est pas un ratio de Sharpe.
  - GKX prédisent les rendements par MSE, avec arrêt anticipé sur 12 ans de validation, L1 et ensemble de graines. Les réseaux profonds n'apportent rien (NN3 : R² 0,40 %, et 0,70 % sur les 1 000 plus grandes).
  - DT Tab. 3 : prendre le Sharpe comme récompense ne donne pas le meilleur Sharpe.
  - Velay : la récompense change presque rien ; la représentation compte.
- **Preuve chez nous** (01 §1.2) : la perte de rang donne −1,02 %/an ; le mélange rang+IR (0,7/0,3) donne +1,53 % contre +1,61 % ; le linéaire de rang donne IR 0,01. Aucun objectif de substitution n'a battu l'IR.
- **Changement concret** :
  1. tester la perte quadratique AIPM (MSRR sur w'r avec ridge), ou une MSE sur rendement excédentaire normalisé ;
  2. ajouter un arrêt anticipé sur les 12 derniers mois de la fenêtre, comme GKX.
  - Le test « rang » déjà fait ne couvre pas cela : il utilisait un IC de Pearson et la fenêtre sans arrêt anticipé.
- **Gain attendu pour la prédiction** : **inconnu à moyen**.

### #2 Combinaison des graines par z-score, échelle perdue

- **Sources** : AIPM §4.3 ; GKX §2 (ensembles de graines). La règle « alpha = IC × vol × score » (Grinold & Kahn) est **hors corpus** (`plan/08` l. 105).
- **Ce que disent les sources** : AIPM moyenne 10 graines et note qu'« au-delà, aucun effet ». GKX moyennent les prévisions. Nous en utilisons 30 : plus de graines n'aidera pas.
- **Preuve chez nous** (01 §3) : les PPO à `m` libre (`libre`, `libre_long`) perdent de −0,13 % à −4,36 %/an en excédent et de 1,0 à 1,6 d'IR face au scoreur seul. L'échelle ne s'apprend donc pas avec ces données.
- **Changement concret** :
  - fixer m par un **budget d'écart de suivi cible**, estimé a priori à partir de l'IC (~0,01) et de la dispersion des notes, au lieu de m = 1 « sans sens économique » ;
  - mesurer l'ablation par graine avec les mêmes notes z-scorées que celles du portefeuille.
- **Gain attendu** : **faible à moyen** (surtout de la stabilité).

### #3 Validation croisée par blocs, IC80 bootstrap sur 8 écarts

- **Sources** : PBO Déf. 2.2, §1, §4-5 ; DSR (section sur le hold-out) ; AIPM et GKX (walk-forward ou échantillons ordonnés) ; Hoque §8.7 (`04_rl_portefeuille/Hoque_revue_2512.10913.pdf`, fiabilité faible).
- **Ce que disent les sources** :
  - le hold-out n'est pas recommandé sous ~1 000 observations (PBO §1) ;
  - une validation réutilisée 20 fois au seuil de 5 % donne un faux positif attendu (DSR) ;
  - **purge, embargo et CPCV sont hors corpus** : l'extrait de López de Prado ne contient que le chapitre 1 (`plan/07` C21). Hoque §8.7 dit seulement que ces outils « peuvent être insuffisants pour le RL ».
- **Implication** : la fuite de régime que tu soupçonnes (le PPO apprend sur des années futures) est réelle. Aucune source locale ne la quantifie.
- **Changement concret** : un **walk-forward ancré** pour le gérant (comme GKX et AIPM), la PBO sur toutes les variantes entraînées jusqu'au bout (N ≫ 10), le DSR avec le registre des essais.
- **Calcul maison** (pas une citation) : l'IR annualisé a une erreur type ≈ √(12/T) à SR faible. Pour T = 85 mois, ≈ 0,38. Cela correspond au contrôle négatif de 01 (IR −0,27 ± 0,47). Un écart de 0,01 à 0,1 d'IR n'est détectable que par comparaison appariée très corrélée.
- **Gain en prédiction** : nul. **Gain en fiabilité de la mesure** : fort.

### #4 Gérant scalaire (m, c), γ = 0,3

- **Sources** : DT (unité marché, Tab. 3) ; BlindTrade §4.3 ; Dirichlet Prop. 3 ; Pippas §2.4 et §4 (`04_rl_portefeuille/Pippas_et_al_2025_RL_Quant_Finance_Survey_2408.10932.pdf`) ; HRT.
- **Ce que disent les sources** :
  - le volatility-managed (Moreira & Muir) et Cederburg et al. 2020 sont **hors corpus** ;
  - la source locale la plus proche est l'unité marché de DT : une position de marché apprise par LSTM, avec −MDD comme récompense. Le MDD tombe à 22,6 % contre 49,9 % pour le marché (DJIA, test 2000-2018, qui contient 2008). Avec le rendement ou le Sharpe comme récompense, le MDD dépasse 45 % ;
  - un agent neutre au risque a un gradient myope (Dirichlet Prop. 3) ;
  - Pippas §2.4 : en mensuel, les données sont rares et le PPO on-policy est peu efficace. Pippas §4 : la volatilité est étonnamment absente des états, et ajouter des variables n'améliore pas forcément.
- **Raisonnement maison, sans source** : notre état (volatilité, VIX) ne dépend pas de l'action. C'est un bandit contextuel, où γ ne change presque rien. Les 85 mois d'apprentissage excluent 2020 (stress).
- **Changement concret** :
  1. entraîner et évaluer le gérant sur des données incluant des krachs (voir §3) ;
  2. juger sur MDD et queue de distribution, pas sur l'IR seul, comme DT.
- **Gain attendu** : **moyen** pour la protection du risque, **faible** pour l'IR.

### #5 Réplicat d'indice maison

- **Sources** : **aucune dans le corpus** sur l'erreur de suivi d'une pondération reconstruite, ni sur la reconstruction de l'IWF S&P. Repères indirects : JKP (pondération plafonnée au 80e centile NYSE) ; FINSABER (`03_llm_finance/FINSABER_2505.07078.pdf`, constituants historiques avec radiés).
- **Preuve chez nous** (01) : l'écart total aux poids S&P passe de 3,2 % à 2,6 % après la correction du flottant. En validation, le réplicat fait +0,49 %/an avec un IR de 1,386 : avec une erreur de suivi minuscule, cet IR n'a aucun sens.
- **Références à chercher** : S&P Dow Jones Indices, *S&P U.S. Indices Methodology* (IWF, rebalancement trimestriel) ; Petajisto 2010, *The index premium and its hidden cost for index funds* ; Chen, Noronha & Singal 2004 (révisions d'indice).
- **Changement concret** : entraîner et mesurer contre une seule référence (le réplicat corrigé, ou ^SP500TR, pas les deux), et reporter séparément l'écart réplicat / indice.
- **Gain attendu** : **inconnu** pour la prédiction. Il supprime un pari involontaire contre l'indice (taille, mégacaps).

### #6 Portefeuille multiplicatif sans plafond ni budget de part active

- **Sources** : HRT §3 (plafond 5 % par titre, budget de turnover 0,20/jour) ; BlindTrade §3.6 (masque top-20, inertie η = 0,10) ; JKP (pondération plafonnée) ; Zhang IJCAI-25 Alg. 1 (`04_rl_portefeuille/Zhang_et_al_IJCAI25_Heuristic_Guided_IRL_Portfolio.pdf` : plafond sectoriel ⌊αK⌋ et filtre de corrélation) ; Dirichlet (repli = 1/N) ; `plan/09` l. 391 (plafond par action, nombre minimal).
- **Preuve chez nous** (03) : Apple +2,5 pts en moyenne (+9 pts pour S en 2019-2020) ; un seul titre fait +158 pb sur août 2020 ; 75 titres effectifs contre 123 pour l'indice. La neutralité sectorielle, testée, coûte −1,43 pt/an (01 §1.6).
- **Preuve externe** : Zhang — sans contrainte sectorielle, le rendement est un peu plus haut mais le MDD passe de −10 % à −15 %.
- **Changement concret** : plafonner |w − w_idx| par titre (2 à 3 pts), ou borner le rapport w/w_idx, au lieu de la neutralité sectorielle stricte déjà rejetée. Ajouter un budget d'écart de suivi.
- **Gain attendu** : **moyen**, surtout en réduisant le risque idiosyncratique concentré sur 1 à 3 titres.

### #7 Graphe agrégé par moyennes, poids ≥ 0, 1 saut, sans attention par relation

- **Sources** : voir la partie 2 (§4). Résumé :
  - DT Tab. 4 : en long seul (CSI100), les types de graphe se valent ;
  - AIPM §4.5.4 : les liens observables n'expliquent que 18 % de l'attention ; un modèle « liens » à K scalaires atteint SR 3,90 contre 3,61 pour BSV.
- **Gain attendu** : **moyen** pour une architecture beaucoup plus petite, **inconnu** pour un GNN plus riche.

### #8 Rangs avec NaN → rang médian, 398 colonnes

- **Sources** : AIPM §4.1 ; GKX §2 ; JKP.
- **Ce que disent les sources** :
  - AIPM garde les 132 caractéristiques JKP à moins de 30 % de manquants, retire les observations à plus d'un tiers de manquants et les « nano » (< 1er centile NYSE), et met le manquant à 0. C'est identique à notre DEC-44 ;
  - GKX mettent la médiane ;
  - JKP : 153 facteurs forment 13 thèmes, avec une corrélation intra-thème > 0,5 pour 10 thèmes sur 13.
- **Preuve chez nous** (01 §1.1) : retirer 23 sources améliore l'IR (0,63 contre 0,46 pour `complet`, 3 graines), mais seulement pour 1 graine sur 3, donc elles sont gardées.
- **Écart avec AIPM** : nous gardons des colonnes jusqu'à 90 % de vide (`panneau.py:1937-1975`), soit un seuil bien plus lâche que le leur.
- **Changement concret** : seuil de couverture ≥ 70 %, drapeau par colonne, moyenne par thème JKP. Imputation apprise (Freyberger et al.) : hors corpus.
- **Gain attendu** : **moyen**, par réduction du sur-paramétrage.

---

## 2. Pourquoi les scoreurs s'effondrent (IR 0,9-1,2 en 2013-2020 → 0,16-0,44 en 2021-2022)

| Hypothèse | Ce que dit la source | Preuve chiffrée | Applicable ici |
|---|---|---|---|
| **a. Décote hors échantillon normale** | AIPM Tab. 1 : tous les modèles s'aplatissent après 2002 | Transformeur 4,57 → 3,37 (−26 %), MLP 4,31 → 3,07 (−29 %), linéaire BSV 3,60 → 2,03 (−44 %). Avramov & He §5.2.4 : Sharpe glissant en forte baisse après 2000 | Oui : la décote attendue est de 25 à 45 %, pas 85 % |
| **b. Signaux utilisés avant leur publication** | AIPM Tab. 11 ; JKP | −17 % (transformeur), −15 % (MLP), −27 % (linéaire). JKP : alpha 0,45 → 0,31 %/mois après publication (−1/3) | Oui : gonfle surtout l'échantillon 2013-2020 (point 13, partie 2) |
| **c. Sélection du meilleur de N essais** | DSR : SR0 = √V·((1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(Ne))) | Calcul ci-dessous | Oui |
| **d. Bruit d'échantillon** | DSR (variance du SR) | Calcul ci-dessous | Oui |
| **e. Sur-apprentissage d'un IR de fenêtre** | Velay : les agents mémorisent les gagnants ; IR Quotient attendu ≈ 0,6 | IR Quotient (calcul maison, IR 2021-22 / IR 2013-20 de 01) : L 0,16, S 0,14, G **0,48** | Oui : G est proche du niveau de Velay, L et S bien en dessous |
| **f. Régime / marché agité** | FINSABER §7 (les stratégies actives ne battent pas l'achat-conservation en marché haussier) ; BlindTrade App. D (Sharpe 0,69 contre 1,06 sur la fenêtre étendue) ; HRT Tab. 6 (moins bien que le marché en 2020) ; Dirichlet §5 (tarification des caractéristiques très instable) | — | Partiellement (hypothèse H2 du plan 11) |
| **g. Concentration / mégacaps** | AIPM Tab. 7 : Sharpe méga 1,84 / grandes 2,70 contre micro 4,42 ; GKX Fig. 7 : momentum et faible volatilité plus forts chez les grandes | — | Partiellement |
| **h. Biais de style (taille −, bêta +, momentum +, faible volatilité −)** | JKP (le thème « faible risque » pèse dans le portefeuille tangent) ; FINSABER Tab. 4 (meilleure sélection du composite : faible volatilité, SR 0,703) ; KTD-FIN Tab. 8 (les modèles ML chargent sur faible volatilité + momentum) | 03 §A4 : expositions actives −0,06 à −0,08 σ (taille), +0,04 à +0,08 σ (bêta), +0,06 à +0,07 σ (momentum) ; −2,6 à −3,9 pts sur le décile de plus faible volatilité | Partiellement : les expositions sont petites |

**Calculs maison (à vérifier)**
- *Sélection.* N = 22 scoreurs mesurés (01 §5). Avec un écart-type d'IR entre essais de ≈ 0,25 (IR par graine ± 0,19 à 0,31, 01 §1.4), SR0 ≈ 0,25 × (0,4228 × 1,69 + 0,5772 × 2,13) ≈ 0,25 × 1,94 ≈ **0,5**. L'IR 2013-2020 retenu (≈ 1,2) est donc gonflé de **0,4 à 0,6** par le seul choix du meilleur. L'écart-type de 0,25 est une hypothèse.
- *Bruit.* En validation, T = 24 mois, donc erreur type ≈ √(12/24) ≈ **0,7**. L'écart observé (1,2 → 0,2) vaut ≈ 1,4 erreur type. Après retrait de la décote attendue (~−30 %) et de la sélection (~−0,5), l'écart restant est de l'ordre de **1 erreur type** : pas statistiquement exceptionnel.
- *Style.* Une exposition active de 0,06 σ, avec une prime de 3 à 5 %/an par σ en long-short, pèse ≲ 0,3 %/an. L'alpha de +2,3 %/an en échantillon ne vient donc pas surtout des biais de style. Il vient de **paris sur quelques titres** (Apple, Home Depot, Disney…), ce qui correspond à « le mois tient à 1 à 3 titres » (03).

**Ce que cela implique, par ordre de coût**
1. Mesurer l'IR Quotient et l'IR Trend de Velay sur chaque scoreur : aucun des deux n'est calculé (non vu dans 01 ni 02). Coût : nul.
2. Régression d'attribution façon Barra (KTD-FIN Tab. 4-5, éq. 1) : régresser les rendements actifs sur des rendements de facteurs, et pas seulement mesurer les expositions. Cela donne l'alpha de sélection net du style, en échantillon et hors échantillon.
3. Ne juger le scoreur que contre un comparateur à arbres et des règles simples (faible volatilité, momentum, 1/N). KTD-FIN : LightGBM sur 9 variables fait aussi bien ou mieux que les LLM. FINSABER : les règles simples battent les agents. `mesure.top_k` n'est utilisé nulle part (02 §4).

**Classement par gain attendu pour la prédiction** : filtre de publication OSAP (**moyen**) ; plafond par titre (**moyen**) ; moins de colonnes (**moyen**) ; effet de régime (**inconnu**).

---

## 3. Pourquoi le PPO n'ajoute presque rien, et ce que la littérature recommande

**Causes convergentes dans le corpus**

1. **RL = contrôle des frais, pas un signal.** BlindTrade §4.3 : le top-20 à parts égales sans RL a un turnover de 139 %/jour et un Sharpe de −1,17 après frais ; le RL ramène le turnover à 1,7 %/jour (Sharpe 1,08). Chez nous la rotation est de ~27 %/mois avec 2 à 10 pb de spread : frais ≈ 0,15 à 0,3 %/an (calcul maison). Il n'y a presque rien à contrôler.
2. **Repli sur la référence quand le signal est instable.** Dirichlet §5 et éq. 22 : une caractéristique n'influence durablement la politique que si son gradient est grand ET de signe stable. Résultat de l'article : agent ≈ 1/N, différence non significative (p de 0,82 à 0,998). Chez nous, B vaut +0,003 d'IR face à la règle (01 §4).
3. **Trop peu de données pour un algorithme gourmand.** Velay : ~2 500 points en 20 ans, IR Quotient ≈ 0,6, agents qui mémorisent les gagnants ; l'algorithme compte peu, la représentation beaucoup. Pippas §2.4 : en mensuel, les données sont rares et le PPO on-policy les jette après chaque mise à jour.
4. **Décision scalaire et exogène.** Voir point 4 : bandit contextuel à ~85 points, avec 18 paramètres pour B.
5. **Sensibilité faible par construction.** 03 §B5 : B ajoute ~12 % à la réaction de la règle (−0,016 contre −0,153 sur m pour +1 σ de volatilité). Causes dans le code : trois niveaux fixes {0,6 ; 1 ; 1,3}, biais initial (0,1 / 0,8 / 0,1), l2 = 1e-2 vers l'initialisation. Le CUSUM n'a quasi aucun poids appris : l'alerte ne se déclenche qu'1 mois sur 85, car S repart de 0 à chaque bloc (03 §B1).
6. **Le crash n'est pas dans l'apprentissage.** Le stress 2020 est exclu. DT (unité marché, −MDD) montre que le gain d'un contrôleur de marché apparaît quand l'échantillon contient une crise (2008).

**Ce que la littérature locale recommande pour un « RL superposé à un signal »**

| Piste | Source | Preuve | Changement concret | Gain attendu |
|---|---|---|---|---|
| RL hiérarchique avec couche de faisabilité (réduire / garder / renforcer) | HRT §3 éq. 2-6 (Sharpe 1,24 ± 0,06, QQQ 0,80) ; Pippas §9 (hiérarchique peu exploré) | HRT : moins bien que le marché en 2020 ; 89 actions fixes ; 1 an de validation | Notre B est un niveau haut à 3 options, global ; HRT le fait par actif, avec plafond 5 % et budget de turnover | **faible** |
| Contrôle du risque actif par récompense de drawdown | DT Tab. 3 (−MDD : MDD 22,6 % contre > 45 % avec Sharpe ou rendement) ; HRT éq. 6 (terme de drawdown 0,05) | A+dd chez nous : aucun gain (01 §4), mais testé sans données de crise | Récompense = −(écart de suivi) ou −MDD relatif, entraînée sur des données longues avec crises | **moyen** (protection), **faible** (IR) |
| Méta-contrôleur / choix entre options | LLM4Teach éq. 1 (π_T = Σ Pr(k) π_k) ; revue cyber §3 (Slate-MDP) ; Act-Then-Measure (valeur de la mesure) | LLM4Teach : gain quand la récompense est rare (≤ 10 % de succès sans professeur). La nôtre est dense mais bruitée | B est déjà un mélange d'options fixes. Le gain de LLM4Teach ne se transpose pas : le problème ici est le bruit, pas la rareté | **faible** |
| RL off-policy comme comparateur | Pippas §2.4 (« en mensuel, les méthodes off-policy pourraient mieux utiliser des données rares ») ; Top-K off-policy (Chen : correction π/β plafonnée à e³) | Aucune mesure financière | SAC sur log-poids ou sur m, comme comparateur d'algorithme. Offline RL (CQL, IQL) : **hors corpus** | **inconnu** |
| Tirage aléatoire de mois plutôt que chaînes chronologiques | Dirichlet Fig. 3-4 : le tirage aléatoire fait mieux que l'ordre chronologique | Résultat sur 2000-2020, non répliqué | Nos chaînes de 12 mois (γ = 0,3) pourraient devenir des épisodes d'un pas tirés au hasard (c'est de toute façon un bandit) | **faible** |
| Données longues 1982-2023 avec crises | DT (apprentissage 1971-1999, test 2000-2018) ; AIPM (1963-2022) ; GKX (1957-2016) ; Velay (~2 500 points insuffisants) | DT : MDD divisé par ~2 | Plan « deuxième boucle » appliqué au gérant, avec 1987, 1998, 2000-02, 2008 | **moyen** à **fort** (contrôle du risque) |
| Augmentation / données synthétiques | Xia et al. 2026 (générateur conditionné par 46 séries FRED + adversaire macro, mono-actif, quotidien) ; Kuo et al. 2021 (marché virtuel : aucun gain sur grandes capitalisations) ; Carr & López de Prado (contrôle sur marche aléatoire) ; Terranova 2024 et NASimEmu (permutation d'identifiants, univers variés) ; Velay (univers de 20 actions tirées au hasard) | Aucun gain démontré en finance mensuelle | Univers tirés au hasard et permutation de l'ordre des titres à l'entraînement ; contrôle sur marche aléatoire. Pas de marché virtuel | **faible** |
| γ plus grand | BlindTrade et HRT (γ = 0,99), LLM4Teach (γ = 0,99) | — | Sans effet attendu si le problème est un bandit | **faible** |

---

confiance : moyenne — lecture complète de 01, 02, 03, des notes de lecture, de plan/07 et plan/08, sans relecture des PDF (références par §/Tab., sans numéro de page) ; plusieurs gains sont des paris raisonnés ou des calculs maison.

---

# 04 — État de l'art LOCAL (partie 2 sur 3) : points 9 à 16, §4 GNN, §5 portefeuille relatif à un indice

Même légende de sources que la partie 1. Mêmes limites : références par §/Tab. issues des notes de lecture, pas de page, aucun chiffre ≥ 2023.

---

## 1 (suite). Les choix fragiles 9 à 16 du §6 de 02

### #9 Le scoreur ne voit aucun contexte macro
- **Sources** : GKX §2-3 (8 variables macro × 94 caractéristiques, 920 variables) ; AIPM Tab. 6.
- **Ce que disent les sources** : GKX trouvent que macro × caractéristiques aide. AIPM n'utilise **aucune** macro et montre pourtant que les stratégies de factor timing (PP, PAP, HKS) sont expliquées par l'AIPM.
- **Raisonnement maison** : avec ~85 mois, une grille de 8 variables macro × 398 colonnes est un très mauvais rapport paramètres / échantillon.
- **Changement concret** : un seul état de marché (la volatilité) en modulation d'une partie du modèle, pas une grille complète.
- **Gain attendu** : **faible**.

### #10 Univers, rendements de radiation, survivant résiduel
- **Sources** : FINSABER §4 (distorsion annuelle de 0,1 à 0,9 % pour les biais de survivant et de préinclusion) ; Velay (univers survivant). Shumway 1997 : **hors corpus**.
- **Changement concret** : inscrire cette fourchette dans la section des limites. Aucune correction possible sans CRSP.
- **Gain attendu** : **faible**.

### #11 Fenêtre du scoreur sans embargo (une nuit sur la dernière étiquette)
- **Sources** : Pippas §8 (prix observé en t et action en t = source fréquente de fuite : « introduire un décalage »). López de Prado ch. 7 : **hors corpus**.
- **Situation chez nous** : décision à la clôture d_a, exécution à l'ouverture e_a (décalage déjà présent). Reste le mois b = a−1 dont le rendement court jusqu'à e_a.
- **Changement concret** : retirer ce dernier mois de l'apprentissage, à titre de test.
- **Gain attendu** : **faible**.

### #12 Coûts optimistes, rotation sans dérive dans la perte
- **Sources** : BlindTrade §4 et Tab. 2 (10 pb par unité de turnover ; top-20 à parts égales sans RL : turnover 139 %/jour, Sharpe −1,17 après frais) ; HRT Fig. 3 (avec 50 pb de frais : 1,24 → 0,80, et ≈ 0 pour les méthodes sans hiérarchie) ; A&H (turnover 313 %/mois, point mort 42,5 pb) ; Dirichlet (pénaliser les frais n'a rien donné).
- **Calcul maison** : avec une rotation de ~27 %/mois et un spread de 2 à 10 pb, les frais sont de l'ordre de 0,15 à 0,3 %/an, bien en dessous des excédents visés. Le signal ne se perd pas là.
- **Changement concret** : stress de coûts ×5 et ×10 pour la mesure (comme HRT Fig. 3) ; pénaliser la rotation avec dérive dans la perte.
- **Gain attendu en prédiction** : **faible**. Gain de lecture honnête : moyen.

### #13 Signaux OSAP utilisés avant leur publication (170 signaux dès 2010)
- **Sources** : AIPM Tab. 11 (n'utiliser une caractéristique qu'après sa publication : transformeur 4,57 → 3,79, MLP 4,31 → 3,68, linéaire BSV 3,60 → 2,61) ; JKP (alpha 0,45 → 0,31 %/mois après publication, soit −1/3) ; GKX (délais de publication 1 / 4 / 6 mois).
- McLean & Pontiff 2016 (−58 %) : **hors corpus**, à chercher.
- **Pourquoi c'est important** : c'est une **cause directe de l'écart échantillon / hors échantillon**. Un signal publié après 2010 a des rendements 2013-2020 gonflés par l'anticipation.
- **Changement concret** : attacher à chaque signal OSAP son année de publication (champ de la documentation OSAP) et ne l'utiliser qu'après cette date ; retirer les signaux dont l'échantillon de publication dépasse la date de décision.
- **Gain attendu** : **moyen**, avec un fort impact sur le diagnostic.

### #14 Secteur de repli = SIC actuel, TNIC prolongé
- **Sources** : A&H note 2 et Parsons Tab. 9 (`02_liens_entreprises/Parsons_Sabbatucci_Titman_2020_...pdf` : l'adresse actuelle de Compustat crée un biais d'anticipation ; avec 20 % d'erreur l'effet tombe d'un tiers, avec 50 % il disparaît) ; Barrot & Sauvagnat (Infogroup corrige 13-15 % des adresses). Kahle-Walkling 1996 : **hors corpus**.
- **Changement concret** : compter la part des lignes en repli (déjà journalisée dans `secteur_repli_sic_actuel`) et mesurer l'IR sans elles.
- **Gain attendu** : **faible**.

### #15 Normalisation et règle du PPO calculées sur des mois futurs
- **Sources** : DSR et PBO (la sélection répétée sur la validation devient un essai) ; Velay (IR Quotient et IR Trend à surveiller) ; AIPM et GKX (apprentissage toujours sur le passé seul). Aucune source locale ne quantifie l'effet.
- **Changement concret** : σ_c et la standardisation en fenêtre croissante sur le seul passé.
- **Gain attendu** : nul en prédiction. La règle fixe est légèrement avantagée dans les blocs : l'écart B − règle de +0,003 d'IR (01 §4) est à lire dans ce contexte.

### #16 B : appris par actions tirées, évalué par l'espérance du mélange ; terme de drawdown de A+dd
- **Sources** : HRT §3 (seuil de confiance 0,58 comme abstention) ; Ask the Expert (évaluation déterministe) ; Huang & Ontañón (`06_methodes_rl/Masquage_actions_2006.14171.pdf` : un masque retiré à l'évaluation dégrade) ; DT Tab. 3 (récompense −MDD supérieure au Sharpe) ; HRT éq. 6 (terme de drawdown de 0,05) ; Pippas §5.2.4-5.2.5 (récompenses composites à normaliser) ; Hoque Fig. 2 (récompense simple contre façonnée : p = 0,120, fiabilité faible).
- Aucune source locale ne tranche la cohérence de l'espérance du mélange avec l'objectif PPO. Principe général : la politique évaluée doit être celle qui est apprise.
- **Changement concret** : évaluer B aussi par argmax et par échantillon, et reporter les trois.
- **Gain attendu** : **faible**.

---

## 4. Le GNN (moyenne par type, un saut, poids ≥ 0, sans attention) contre les GNN financiers publiés

Notre GNN : moyenne par type de lien, concaténée à h dans un MLP, 1 saut, poids = rangs ]0, 1], porte linéaire d'attributs, pas d'attention par relation, ~57 k paramètres pour ~60 mois.

| Aspect | Ce qui est publié | Preuve chiffrée | Changement pour nous | Gain attendu |
|---|---|---|---|---|
| **Relations hétérogènes** | Revue GNN §4.4 (`04_rl_portefeuille/Revue_GNN_finance_2111.15367.pdf`) : agrégation intra-relation puis **inter-relation par attention** (éq. 6-7). Sun CIKM'24 : attention séparée par type de graphe (MGAN éq. 2-4). BlindTrade : GATv2 à 4 têtes, 2 couches, nœuds 394 → 128. R-GCN et HGT : **hors corpus** | BlindTrade : sans graphe, 0,62 ± 0,50 contre 1,40 (−0,78, la plus grosse perte). Sun : sans graphe, 34 % → 4,6 % sur SSE50 mais 88 % → 69,5 % sur NDX100 | Attention par relation (R-GCN / HGT) | **inconnu**. Notre ablation donne le GNN en dessous de la version sans graphe (IR −0,18, 30 graines, 01 §1.4). BlindTrade et Sun testent sur une seule année |
| **Long seul** | DT Tab. 4 : sur CSI100 (short interdit) les types de graphe se valent ; sur DJIA et HSI : causal (PC) > industrie > corrélation | — | S'attendre à un gain plus faible du graphe en long seul | — |
| **Modèle « liens » à peu de paramètres** | AIPM §4.5.4 : A = I + Σ b_k L_k (K scalaires appris) | SR 3,90 (après 2002 : 2,60) contre 3,61 (2,14) pour BSV, et 4,78 (3,46) pour le transformeur. Les liens expliquent **18 %** de l'attention ; client / fournisseur quasi nul (0,27) ; taille (β 22,4) et liquidité dominent. Additif avec le transformeur (corrélation 59 %) | Remplacer les 22 canaux × 32 dimensions par **K scalaires appris** sur des matrices de liens normalisées, en plus d'une attention libre | **moyen** |
| **Poids signés** | Antón & Polk (actionnaires communs → retournement) ; Avramov & He Tab. 2 (matrice Ψ à signes mixtes) ; Zhang IJCAI-25 (graphes de corrélation positif et négatif) ; Kudo et al. via Revue GNN §5 | Avramov & He : Ψ plein SR 2,21 contre 1,42 (diagonal), mais portefeuilles triés, long-short, sans coûts | Poids signés par type de lien. Chez nous : rangs ]0, 1] (`panneau.py:1698-1716`), le signe n'est porté que par le MLP | **moyen à faible** |
| **Temporels / dynamiques** | Revue GNN §4.5 : EvolveGCN (les poids du GCN évoluent) ; Sun (graphe dynamique = corrélation de Spearman recalculée) ; Zhang (mensuel) | Pas de comparaison chiffrée avec un réentraînement glissant | Notre démarrage à chaud mensuel joue déjà ce rôle ; le comparer à un réentraînement complet (oubli catastrophique, revue cyber §5) | **inconnu** |
| **Hypergraphes** | **Hors corpus** | — | Références : STHAN-SR (Sawhney et al. 2021), Feng et al. 2019 (RSR) | **inconnu** |
| **Profondeur** | A&H Tab. 8 : liens indirects (niveau 2) dominants pour les actions peu couvertes (72 pb contre 15 pb) ; Barrot & Sauvagnat : propagation sur 2 sauts ; revue cyber §5 : sur-lissage au-delà de 1-2 couches sans attention | Chez nous `complet_blocs2` (2 blocs) : IR +0,07 seulement (01 §1.1) | 2 sauts uniquement sur clients / fournisseurs | **faible** |
| **Arêtes absentes** | A&H : analystes en commun = **seule** arête significative chez les grandes (IR 1,71, alpha 5 facteurs 1,19 %/mois pondéré). Parsons Tab. 7 : même ville, **autre secteur**, garde sa force chez les grandes | Nos 12 relations n'ont **aucune arête analystes** (I/B/E/S payant). Notre groupe « ville » inclut le même secteur | Arête « ville, autre secteur », limitée à la moyenne du dernier mois des voisins | **faible à moyen** |
| **Rendement des voisins** | A&H Tab. 5 : chez les grandes, seul le rendement du dernier mois des actions liées reste significatif. Lee et al. Tab. 5 : interaction taille −0,588 pour un coefficient de base de 0,868. Cohen & Frazzini : le momentum client sur 12 mois n'est pas significatif chez les grandes. Barrot & Sauvagnat : absorbé en 21 jours | Chez nous : retirer les voisins aide (+0,41 pt/an, 30 graines, 01 §1.4) | Résultat **cohérent** avec la littérature : ne garder que les rendements du dernier mois | — |
| **Évaluation des graphes** | Revue GNN §6.1 : personne ne compare la qualité de graphes différents ; les arêtes par similarité dupliquent l'information des variables. Matsunaga et al. (Revue GNN, Tab. 2 supplément) : seule étude à ablater des sous-ensembles de relations avec un Sharpe | — | Ablation par type d'arête (jamais lancée sur le panneau actuel : F2 non cochée, 01 §1.1) | **inconnu** |

---

## 5. Portefeuille relatif à un indice

- **Budget de risque actif et dimensionnement des paris**
  - Grinold & Kahn (alpha = IC × vol × score, √BR) : **hors corpus** (`plan/08` l. 105). En local, `plan/00` l. 218 et `plan/09` l. 60 et 391 en reprennent le principe sans le chiffrer.
  - Chez nous, `libre` (m ∈ [−1, 4]) perd de 0,1 à 6,9 pt/an face au scoreur seul : l'échelle des paris ne s'apprend pas.
  - Changement concret : fixer m par une cible d'écart de suivi calculée avec l'IC mesuré (point 2).
  - Gain : **moyen**.
- **Neutralité de facteurs**
  - Zhang : plafond sectoriel + filtre de corrélation, MDD −10 % contre −15 % sans.
  - Chez nous : neutralité sectorielle −1,43 pt/an, IR −0,35 (01 §1.6).
  - Aucune source locale sur la neutralité bêta ou taille. À tester : neutraliser seulement bêta et taille, laisser les secteurs libres.
  - Gain : **faible à moyen**.
- **Plafonds**
  - HRT (5 % par titre, turnover 0,20/jour), BlindTrade (top-20, η = 0,10), JKP (pondération plafonnée au 80e centile NYSE). Voir point 6.
  - Gain : **moyen**.
- **Flottant et réplicat**
  - Rien en local (point 5).
  - Gain : **inconnu**.
- **Comparateurs obligatoires**
  - FINSABER (achat-conservation, 1/N, règles simples) ; Zhang (règle gloutonne) ; KTD-FIN (arbres LightGBM). Aucun n'est dans 01.
  - Gain : nul en prédiction, fort pour la lecture.

---

confiance : moyenne — lecture complète de 01, 02, 03, des notes de lecture, de plan/07 et plan/08, sans relecture des PDF (références par §/Tab., sans numéro de page) ; les gains sont des paris raisonnés ou des calculs maison, aucune source locale ne traitant un portefeuille long seul mensuel de mégacaps net de frais.

---

# 04 — État de l'art LOCAL (partie 3 sur 3) : §6 protocole, §7 autres pistes, §8 classement final, §9 références à chercher

Mêmes sources et mêmes limites que les parties 1 et 2 (références par §/Tab. issues des notes de lecture, pas de page, aucun chiffre ≥ 2023).

---

## 6. Protocole de mesure

- **DSR** (`07_synthetique_mesure/Bailey_Lopez_de_Prado_2014_Deflated_Sharpe_Ratio.pdf`)
  - À calculer, avec le registre des essais. Notre N est d'au moins 46 variantes (01 §5), plus les graines.
  - SR0 augmente avec N et avec la variance des SR essayés. N indépendant ≈ ρ̂ + (1−ρ̂)·M, non fiable quand M > T (annexe A.3). Ici T ≈ 85 mois et M est de l'ordre de centaines : la correction par corrélation moyenne n'est pas fiable.
  - Exemple de la source : SR annualisé 2,5 sur 5 ans avec N = 100 essais donne un DSR de 0,90, sous le seuil de 0,95.
  - Ni DSR ni PBO ne sont calculés dans le code (02 §4 et §7).
- **PBO / CSCV** (`07_synthetique_mesure/Bailey_et_al_2017_Probability_Backtest_Overfitting.pdf`)
  - Colonnes = configurations entraînées jusqu'au bout. Avec T = 85 mois, S = 16 blocs donne ~5 mois par bloc (§4) ; N ≫ 10 est respecté.
  - Limites de la source (§5) : fournir tous les essais ; ne jamais s'en servir pour guider la recherche ; une rupture structurelle hors échantillon n'est pas couverte ; une PBO élevée ne veut pas dire qu'aucune stratégie n'est valable.
  - Ne pas y mettre la validation 2021-2022 : CSCV permute passé et futur.
- **Tests multiples**
  - DSR (section hold-out) : une validation utilisée 20 fois au seuil de 5 % donne un faux positif attendu.
  - Notre 2021-2022 a été lue une seule fois, ce qui est correct. Mais le choix des 3 scoreurs a été fait sur ~46 variantes en walk-forward 2013-2020, sans correction.
  - Pippas §6.1 : la sélection répétée d'un algorithme sur la validation est elle-même un essai.
- **Walk-forward avec purge et embargo**
  - López de Prado ch. 7 et 12 : **hors corpus** (l'extrait ne contient que le chapitre 1, `plan/07` C21).
  - Local : AIPM et GKX font du walk-forward pur, entraînement sur le passé seul. C'est ce que le PPO v2 ne fait pas (validation croisée par blocs sur mois passés ET futurs, 02 §3.5).
  - Hoque §8.7 (fiabilité faible) : purge et CPCV « peuvent être insuffisants pour le RL ».
- **Nombre de graines**
  - AIPM : 10, « au-delà aucun effet ». BlindTrade : 20 (20 gagnantes sur 20). Velay : 5. PPO d'origine : 3. Terranova : indicateurs RLiable (moyenne interquartile, intervalles bootstrap) ; Agarwal 2021 est hors corpus.
  - Chez nous : 30 pour les scoreurs, 10 pour les PPO. C'est suffisant. Ce qui manque : le bootstrap **par bloc** et un test **apparié** entre variantes.
- **Contrôle négatif**
  - BlindTrade : RankIC 0,015 → 0,0004 avec des notes mélangées.
  - Chez nous : IR −0,27 ± 0,47 pour les scoreurs (01 §1.4). À reproduire pour le PPO : permuter les notes en coupe, 10 tirages.
- **Monitoring et alertes**
  - IR Quotient et IR Trend de Velay (non calculés chez nous).
  - Pippas §8 : SR > 3 suspect ; contrôle par facteurs de style (KTD-FIN Tab. 4-5, éq. 1).
  - DeepPocket : poids quasi uniformes mais performance très différente de l'uniforme ⇒ recalculer le rendement à partir des poids journalisés.

---

## 7. Autres pistes locales non essayées

1. **Modèle « liens » à K scalaires** (AIPM §4.5.4) : A = I + Σ b_k L_k. Moins de paramètres, additif avec un transformeur (corrélation 59 %). Voir partie 2, §4. Gain : **moyen**.
2. **Scoreur appris sur un SDF long-short, converti ensuite en tilt long seul** (AIPM éq. 1-9) : AIPM entraîne sans contrainte de signe, nous apprenons directement un softmax relatif à l'indice. Gain : **inconnu**.
3. **Ensemble MLP + transformeur** (AIPM Tab. 4 : corrélation 76 %, tangente ex post 0,60 transformeur + 0,37 MLP). Notre `ens_hetero` (m_d32_lin50 + G) a donné −0,32 pt/an (01 §1.6). Gain : **faible**.
4. **Prévision du S&P agrégé pour doser les liquidités** (GKX Tab. 5 : R² mensuel jusqu'à 1,80 % avec NN3). Nos PPO avec liquidités ont perdu : `libre_long` garde 30 à 56 % de liquidités en 2017, 2019 et 2020 (03 §B6). Gain : **faible**.
5. **Réduction de dimension par thèmes JKP** (13 thèmes) à la place de 398 colonnes (point 8). Gain : **moyen**.
6. **Attribution Barra complète** et **comparateurs simples** (faible volatilité, momentum, 1/N, arbres) : partie 1 §2 et partie 2 §5. Gain : nul en prédiction, fort en lecture.
7. **Fenêtre plus longue** : AIPM Fig. 9 (60 / 120 / 360 mois, même classement). Nos essais : `sans_gnn_f120` IR 0,68 contre 0,78 en 3 graines (01 §1.2). Gain : **faible**.
8. **Lazy Prices par section** (Cohen, Malloy & Nguyen Tab. VII : *Facteurs de risque* est la section la plus forte, 188 pb/mois à parts égales ; 58 pb/mois pondéré chez les grandes) : `similarite_10k_risques` existe déjà dans X. À confirmer qu'elle n'est pas retirée par le nettoyage de colonnes. Gain : **faible**.
9. **Jeton de masque appris pour les entrées et sorties d'indice** (EarnMore §4.2, `04_rl_portefeuille/EarnMore_2311.10801.pdf`) et **permutation de l'ordre des titres** (King et al. Tab. 2 ; test d'invariance à ajouter). Gain : **faible**.
10. **Surveiller l'oubli catastrophique** du démarrage à chaud mensuel (revue cyber §5) : comparer à un réentraînement complet ou à une fenêtre glissante stricte. Gain : **inconnu**.

---

## 8. Classement par gain attendu pour la PRÉDICTION

Aucune ligne n'est « fort » avec preuve locale directe : voir §0 de la partie 1.

| Rang | Piste | Gain | Preuve locale | Changement concret |
|---|---|---|---|---|
| 1 | Entraîner le gérant (et si possible le scoreur) sur 1982-2023 avec crises | **moyen à fort** (pour le risque) | DT (apprentissage 1971-1999, test 2000-2018 : MDD 22,6 % contre 49,9 %) ; AIPM ; GKX | Plan « deuxième boucle » appliqué au gérant ; récompense −MDD relatif |
| 2 | Filtrer les signaux OSAP par date de publication | **moyen** | AIPM Tab. 11 ; JKP | Année de publication par signal |
| 3 | Plafond par titre + budget d'écart de suivi + m calibré par l'IC | **moyen** | HRT, BlindTrade, JKP, Zhang ; notre échec de `libre` | Plafond 2 à 3 pts ; m = cible d'écart de suivi / (IC × dispersion) |
| 4 | Réduire 398 → ~130 colonnes, couverture ≥ 70 %, drapeaux | **moyen** | AIPM §4.1 ; JKP (13 thèmes) | Seuil de manquants ; moyenne par thème |
| 5 | Graphe à K scalaires (A = I + Σ b_k L_k), poids signés, attention libre | **moyen** | AIPM §4.5.4 | Remplacer le GNN à ~57 k paramètres |
| 6 | Perte MSRR / MSE avec arrêt anticipé | **inconnu à moyen** | AIPM éq. 9 ; GKX | Essai à 3 graines puis 30 |
| 7 | Gérant : récompense de risque, RL off-policy en comparateur | **faible à moyen** | DT Tab. 3 ; Pippas §2.4 | SAC ; −MDD |
| 8 | Arête « ville, autre secteur » ; rendement des voisins du dernier mois seul | **faible à moyen** | Parsons Tab. 7 ; A&H Tab. 5 | Relation ajoutée |
| 9 | Interactions macro, coûts réalistes, SIC historique, embargo, évaluation de B par argmax | **faible** | GKX ; BlindTrade ; Parsons | — |
| — | Réplicat IWF exact ; hypergraphes ; offline RL ; attention par relation (R-GCN / HGT) | **inconnu** | **aucune source locale** | Voir §9 |

**Mesure (gain de fiabilité, pas de prédiction)** : DSR + PBO ; IR Quotient et IR Trend ; walk-forward ancré pour le gérant ; contrôle négatif du PPO ; test apparié par bloc ; attribution Barra ; comparateurs à arbres et règles simples.

---

## 9. Ce qui reste inconnu et références à chercher (sans les télécharger)

**Absent du corpus local, donc non tranché**
- l'erreur de suivi d'un réplicat capitalisation × flottant face aux poids S&P réels (point 5) ;
- l'ampleur du biais de radiation (Shumway 1997) et du SIC actuel (Kahle & Walkling 1996) ;
- purge, embargo et CPCV (López de Prado 2018, ch. 7 et 12) ;
- le volatility-managed appliqué au risque ACTIF (point 4) ;
- les GNN hétérogènes à attention (R-GCN, HGT) et les hypergraphes ;
- l'offline RL ;
- l'imputation apprise et l'IPCA.

**Références à chercher (titre, auteurs)**
1. *Volatility-Managed Portfolios*, Moreira & Muir 2017 (JF) ; *On the Performance of Volatility-Managed Portfolios*, Cederburg, O'Doherty, Wang & Yan 2020 (JFE).
2. *Advances in Financial Machine Learning*, López de Prado 2018, ch. 7 (validation croisée purgée) et ch. 12 (CPCV) ; *Active Portfolio Management*, Grinold & Kahn 2000.
3. *Does Academic Research Destroy Stock Return Predictability?*, McLean & Pontiff 2016 (JF) ; *Dissecting Characteristics Nonparametrically*, Freyberger, Neuhierl & Weber 2020 (RFS) ; *Characteristics Are Covariances*, Kelly, Pruitt & Su 2019 (IPCA).
4. *Modeling Relational Data with Graph Convolutional Networks*, Schlichtkrull et al. 2018 (R-GCN) ; *Heterogeneous Graph Transformer*, Hu et al. 2020 ; *Temporal Relational Ranking for Stock Prediction*, Feng et al. 2019 ; *Stock Selection via Spatiotemporal Hypergraph Attention Network* (STHAN-SR), Sawhney et al. 2021.
5. *S&P U.S. Indices Methodology* (S&P Dow Jones Indices) ; *The Index Premium and Its Hidden Cost for Index Funds*, Petajisto 2010.
6. *Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems*, Levine et al. 2020 ; *Conservative Q-Learning for Offline RL*, Kumar et al. 2020.
7. *Deep Reinforcement Learning at the Edge of the Statistical Precipice*, Agarwal et al. 2021 (RLiable), déjà listé hors corpus dans `plan/08`.

**Limites de ce rapport (rappel)**
- Je me suis appuyé sur les notes de lecture, pas sur une relecture des PDF.
- Les calculs « maison » ne viennent d'aucune source : erreur type √(12/T), SR0 du DSR avec N = 22 et écart-type supposé 0,25, frais 0,15 à 0,3 %/an, IR Quotient, argument du bandit contextuel.
- Je n'ai vérifié ni le code ni les données des tableaux de 01 et 03.

---

confiance : moyenne — lecture complète de 01, 02, 03, des notes de lecture, de plan/07 et plan/08, sans relecture des PDF (références par §/Tab., sans numéro de page) ; plusieurs gains sont des paris raisonnés ou des calculs maison, aucune source locale ne traitant un portefeuille long seul mensuel de mégacaps net de frais.
