# 04 — État de l'art LOCAL face aux 16 choix fragiles, à l'effondrement hors échantillon et au PPO inutile

**Écriture** : je n'ai pas d'outil d'écriture. Le rapport est donc renvoyé ici, à copier dans `/Users/gabrielmariebrisson/Documents/invest_graphe/resultats/verification/rapport_20261211/04_etat_art_local.md`.

**Ce que j'ai lu** : les 3 documents 01, 02 et 03, `etat_art/NOTES_DE_LECTURE.md` en entier, `plan/07` en entier et `plan/08` en entier.
- Je n'ai PAS rouvert les PDF. Les références « §, Tab., Fig. » viennent des notes de lecture du 11/11, qui les ont relevées dans les PDF. Je ne donne aucun numéro de page : les notes n'en contiennent pas.
- Je ne cite aucun chiffre ≥ 2023. Les chiffres de validation 2021-2022 sont ceux fournis par 01 et par ta consigne.

Légende des sources (dans `/Users/gabrielmariebrisson/Documents/invest_graphe/etat_art/`) :
- AIPM = `00_modeles/AIPM_..._w33351.pdf`
- GKX = `01_prevision_valorisation/Gu_Kelly_Xiu_2020_...pdf`
- JKP = `01_prevision_valorisation/Jensen_Kelly_Pedersen_2023_...pdf`
- A&H = `02_liens_entreprises/Ali_Hirshleifer_2020_...pdf`
- DT = `04_rl_portefeuille/DeepTrader_Wang_et_al_AAAI21.pdf`
- Revue GNN = `04_rl_portefeuille/Revue_GNN_finance_2111.15367.pdf`
- BlindTrade = `03_llm_finance/BlindTrade_2603.17692.pdf`
- DSR = `07_synthetique_mesure/Bailey_Lopez_de_Prado_2014_...pdf`
- PBO = `07_synthetique_mesure/Bailey_et_al_2017_...pdf`

**Écart de contrat** : tu demandes un rapport exhaustif, donc je dépasse volontairement les 12 lignes habituelles.

---

## 0. Réponse courte

1. **Le corpus local ne contient aucune preuve forte qu'un levier précis fera mieux en prédiction.** Aucun papier ne traite un portefeuille long seul, mensuel, de mégacapitalisations, net de frais, avec ~85 mois d'apprentissage.
   - La meilleure référence (AIPM) donne au mieux 1,84 (méga) à 2,70 (grandes) de Sharpe, en long-short et sans frais.
   - Ce Sharpe est plus bas que tous ceux des papiers de RL ou de LLM, qui sont souvent invraisemblables.
   - Les gains que je classe « moyen » sont donc des paris raisonnés, pas des résultats établis.
2. **L'effondrement 1,2 → 0,2 s'explique en grande partie sans bug**, par trois effets que la littérature locale chiffre. Le détail est en §2.
   - Décote hors échantillon : −30 à −45 % de Sharpe après 2002 (AIPM Tab. 1), et −1/3 d'alpha après publication (JKP).
   - Biais de sélection : on a retenu le meilleur de ~22 scoreurs (formule du DSR).
   - Bruit : sur 24 mois, l'erreur type de l'IR vaut ≈ 0,7. L'écart observé est d'environ 1 erreur type de plus que la décote attendue.
3. **Le PPO n'a presque rien à apprendre**, pour trois raisons convergentes (détail en §3).
   - Les décisions de marché sont exogènes à l'action : c'est un bandit contextuel à ~85 points.
   - Le « contrôle des frais » qui justifie le RL chez BlindTrade est quasi absent ici : mes ordres de grandeur donnent ≈ 0,15-0,3 %/an de frais.
   - Le crash de 2020 est exclu de l'apprentissage, donc le gérant n'a jamais vu le cas où le ciblage de volatilité rapporte.
4. **Pistes non essayées, à plus fort rapport attendu** : voir le classement en §8.
   - Filtrer les signaux OSAP par date de publication et réduire 398 colonnes vers ~130.
   - Plafonner les paris par titre et fixer un budget d'écart de suivi.
   - Remplacer le GNN à 57 k paramètres par un graphe à K scalaires (le modèle « liens » d'AIPM).
   - Entraîner le gérant sur des données longues avec crises.

---

## 1. Les 16 choix fragiles du §6 de 02 (une réponse par point)

**#1 Perte = IR de fenêtre (≈ 60 observations)**
- Source : AIPM §3.1 éq. 9 et §4.3, GKX §2-3 et Tab. 1, DT Tab. 3, Velay (`06_methodes_rl`/`04_rl_portefeuille/Velay_robustesse_2306.10950.pdf`), DSR.
- La source dit :
  - AIPM entraîne un SDF par un objectif **quadratique** (MSRR, min E[(1−w'R)²]), sans pénalité, avec des fenêtres de 60 mois, 10 graines, et des fenêtres de 60/120/360 mois qui donnent le même classement (Fig. 9). Ce n'est pas un ratio de Sharpe.
  - GKX prédisent les rendements par MSE avec arrêt anticipé sur 12 ans de validation, L1 et ensemble de graines. Les réseaux profonds n'apportent rien (NN3 : R² 0,40 %, 0,70 % sur les 1 000 plus grandes).
  - DT Tab. 3 : prendre le Sharpe comme récompense ne donne pas le meilleur Sharpe.
  - Velay : la récompense change presque rien ; la représentation compte.
- Preuve chez nous (01 §1.2) : la perte de rang donne −1,02 %/an, le mélange rang+IR donne +1,53 % contre +1,61 %, le linéaire de rang donne IR 0,01. Aucun objectif de substitution n'a battu l'IR.
- Changement concret :
  1. Tester la perte quadratique AIPM (MSRR sur w'r avec ridge) ou une MSE de rendement excédentaire normalisé.
  2. Ajouter un arrêt anticipé sur les 12 derniers mois de la fenêtre, comme GKX.
  3. Le test « rang » déjà fait ne couvre pas cela : il utilisait un IC de Pearson.
- Gain attendu pour la prédiction : **inconnu à moyen**. Nos essais d'objectifs n'ont pas aidé, mais aucun n'était un MSRR avec arrêt anticipé.

**#2 Combinaison des graines par z-score, échelle perdue**
- Source : AIPM §4.3, GKX §2 (ensembles de graines). L'échelle « alpha = IC × vol × score » vient de Grinold & Kahn : **hors corpus**.
- La source dit : AIPM moyenne 10 graines et note qu'« au-delà, aucun effet ». GKX moyennent les prévisions. Nous en utilisons 30 : plus de graines n'aidera pas.
- Dans nos résultats : tous les PPO à `m` libre (`libre`, `libre_long`) perdent. L'échelle n'est donc pas apprenable avec ces données.
- Changement concret :
  - Fixer m par un **budget d'écart de suivi cible** estimé a priori à partir de l'IC (~0,01) et de la dispersion des notes, au lieu de m = 1 « sans sens économique ».
  - Mesurer l'ablation par graine avec les mêmes notes z-scorées.
- Gain : **faible à moyen** (surtout de la stabilité).

**#3 Validation croisée par blocs, IC80 sur 8 écarts**
- Source : PBO Déf. 2.2, §4-5 ; DSR (section sur le hold-out) ; AIPM (réentraînement mensuel, walk-forward) ; GKX (échantillons ordonnés dans le temps, 18/12/30 ans).
- La source dit :
  - Le hold-out n'est pas recommandé sous ~1 000 observations (PBO §1).
  - Une validation réutilisée 20 fois au seuil de 5 % donne un faux positif attendu (DSR).
  - **Purge, embargo et CPCV sont hors corpus** (l'extrait de López de Prado ne contient que le chapitre 1 ; `plan/07` C21). Hoque §8.7 dit seulement que ces outils « peuvent être insuffisants pour le RL » (fiabilité faible).
- Ce que ça implique : la fuite de régime que tu soupçonnes (apprendre sur les années futures) est réelle. Aucune source locale ne la quantifie.
- Changement concret : un **walk-forward ancré** pour le gérant (comme GKX/AIPM), la PBO sur toutes les variantes entraînées jusqu'au bout (N ≫ 10), le DSR avec le registre des essais.
- Calcul maison (formule du DSR, pas une citation) : l'IR annualisé a une erreur type ≈ √(12/T) à SR faible. Pour T = 85 mois, c'est ≈ 0,38. Cela correspond à l'écart des contrôles négatifs de 01 (IR −0,27 ± 0,47). Un écart de 0,01-0,1 d'IR n'est détectable que par comparaison appariée très corrélée.
- Gain en prédiction : aucun. Gain en **fiabilité de la mesure** : fort.

**#4 Gérant scalaire, γ = 0,3**
- Source : DT §Unité marché et Tab. 3 ; BlindTrade §4.3 ; Dirichlet (`04_rl_portefeuille/Politiques_Dirichlet_2011.05381.pdf`) Prop. 3 ; Pippas §2.4 et §4 ; HRT (`04_rl_portefeuille/HRT_...pdf`).
- La source dit :
  - Le volatility-managed (Moreira & Muir) et Cederburg et al. 2020 sont **hors corpus**.
  - La source locale la plus proche est l'« unité marché » de DT : une position de marché apprise par LSTM, avec −MDD comme récompense. Elle ramène le MDD à 22,6 % contre 49,9 % pour le marché (DJIA, test 2000-2018, qui contient 2008). Avec le rendement ou le Sharpe comme récompense, le MDD dépasse 45 %.
  - Un agent neutre au risque a un gradient myope (Dirichlet Prop. 3).
  - Pippas §2.4 : en mensuel, les données sont rares et le PPO est peu efficace. Pippas §4 : la volatilité est étonnamment absente des états, et ajouter des variables n'améliore pas forcément.
- **Raisonnement maison, sans source** : notre état (volatilité, VIX) ne dépend pas de l'action. C'est un bandit contextuel, où γ ne change presque rien. Les 85 mois d'apprentissage excluent 2020 (stress). Le gérant ne voit donc jamais le cas où réduire m protège.
- Changement concret :
  1. Entraîner et évaluer le gérant sur des données incluant des krachs (voir §3).
  2. Juger sur MDD/queue plutôt que sur l'IR seul, comme DT.
- Gain attendu : **moyen** pour la protection du risque, **faible** pour l'IR.

**#5 Réplicat d'indice maison**
- Source : **aucune dans le corpus** sur l'erreur de suivi d'une pondération reconstruite ni sur la reconstruction de l'IWF S&P.
  - Seuls repères indirects : JKP (pondération plafonnée au 80e centile NYSE) et FINSABER (`03_llm_finance/FINSABER_2505.07078.pdf`, constituants historiques).
- Dans nos résultats (01) : l'écart total aux poids S&P est passé de 3,2 % à 2,6 % après correction. En validation, le réplicat fait +0,49 %/an avec un IR de 1,386 : avec une erreur de suivi minuscule, cet IR n'a aucun sens.
- Références à chercher : S&P Dow Jones Indices, *S&P U.S. Indices Methodology* (IWF, rebalancement trimestriel) ; Petajisto 2010, *The index premium and its hidden cost* ; Chen, Noronha & Singal 2004 (révisions d'indice).
- Changement concret : entraîner et mesurer contre une seule référence (le réplicat corrigé ou ^SP500TR, pas les deux), et reporter l'écart réplicat/indice séparément.
- Gain : **inconnu** pour la prédiction. Il élimine un pari involontaire contre l'indice (taille/mégacaps).

**#6 Portefeuille multiplicatif sans plafond ni budget**
- Source : HRT §3 (plafond 5 %, budget de turnover 0,20/jour) ; BlindTrade §3.6 (masque top-20, inertie η = 0,10) ; JKP (pondération plafonnée) ; Zhang IJCAI-25 Alg. 1 (plafond sectoriel ⌊αK⌋ + filtre de corrélation) ; Dirichlet (repli = 1/N) ; `plan/09` l. 391 (plafond par action, nombre minimal).
- Nos résultats (03) : Apple +2,5 pts en moyenne (+9 pts pour S en 2019-20) ; un seul titre fait +158 pb sur août 2020 ; 75 titres effectifs contre 123 pour l'indice. La neutralité sectorielle a été testée et coûte −1,43 pt/an (01 §1.6).
- Zhang : sans contrainte sectorielle, le rendement est un peu plus haut mais le MDD passe de −10 % à −15 %.
- Changement concret : plafonner |w − w_idx| par titre (ex. 2 à 3 pts) ou borner le rapport w/w_idx, au lieu de la neutralité sectorielle stricte déjà rejetée. Ajouter un budget d'écart de suivi (cf. §5).
- Gain : **moyen**, surtout en réduisant le risque idiosyncratique concentré sur 1 à 3 titres.

**#7 GNN : moyennes, 1 saut, poids ≥ 0, sans attention par relation**
- Voir §4, qui traite aussi le point 4 de ta consigne.
- Réponse courte : DT Tab. 4 montre qu'en long seul (CSI100) les types de graphe se valent. AIPM §4.5.4 montre que les liens observables n'expliquent que 18 % de l'attention.
- Gain : **moyen** pour une architecture beaucoup plus petite, **inconnu** pour un GNN plus riche.

**#8 Rangs avec NaN → 0, 398 colonnes**
- Source : AIPM §4.1, GKX §2, JKP.
- La source dit :
  - AIPM garde les 132 caractéristiques JKP avec < 30 % de valeurs manquantes, retire les obs. avec > 1/3 de manquants et les « nano » (< 1er centile NYSE), et met le manquant à 0. Ce choix est identique au nôtre (DEC-44).
  - GKX mettent la médiane.
  - JKP : 153 facteurs forment 13 thèmes, corrélation intra-thème > 0,5 pour 10 thèmes sur 13.
- Dans nos résultats : retirer 23 sources améliore l'IR (0,63 contre 0,46 pour `complet`), mais seulement pour 1 graine sur 3 (01 §1.1).
- Écart avec AIPM : nous gardons des colonnes à jusqu'à 90 % de vide (seuil `panneau.py:1937-1975`), soit un seuil beaucoup plus lâche que le leur.
- Changement concret : seuil de couverture ≥ 70 %, drapeaux par colonne, moyenne par thème JKP. Imputation apprise (Freyberger et al.) : hors corpus.
- Gain : **moyen** par réduction du sur-paramétrage.

**#9 Le scoreur ne voit aucun contexte macro**
- Source : GKX §2-3 (8 variables macro × 94 caractéristiques, 920 variables) ; AIPM Tab. 6.
- La source dit : GKX trouvent que macro × caractéristiques aide. AIPM n'utilise **aucune** macro et montre pourtant que le factor timing (PP, PAP, HKS) est expliqué par l'AIPM.
- Raisonnement maison : avec ~85 mois, 8 variables macro × 398 colonnes est un très mauvais rapport paramètres/échantillon.
- Changement concret : un seul état de marché (volatilité) en modulation d'une partie du modèle, pas une grille complète.
- Gain : **faible**.

**#10 Univers, rendements de radiation, survivant résiduel**
- Source : FINSABER §4 (distorsion annuelle de 0,1 à 0,9 % pour les biais de survivant et de préinclusion), Velay (univers survivant). Shumway 1997 : **hors corpus**.
- Changement concret : ajouter ce chiffre comme fourchette dans la section limites. Pas de correction possible sans CRSP.
- Gain : **faible**.

**#11 Embargo d'une nuit sur la dernière étiquette**
- Source : Pippas §8 (le prix observé en t et l'action en t sont une source fréquente de fuite : « introduire un décalage »). López de Prado ch. 7 : hors corpus.
- Le projet décide à la clôture d_a et exécute à l'ouverture e_a (décalage déjà présent). Reste le mois b = a−1, dont le rendement court jusqu'à e_a.
- Changement concret : retirer ce dernier mois de l'apprentissage pour le tester.
- Gain : **faible**.

**#12 Coûts optimistes, rotation sans dérive**
- Source : BlindTrade §4 et Tab. 2 (10 pb par unité de turnover ; top-20 à parts égales sans RL : turnover 139 %/jour, Sharpe −1,17 après frais) ; HRT Fig. 3 (avec 50 pb de frais : 1,24 → 0,80, et ≈ 0 pour les méthodes sans hiérarchie) ; A&H (turnover 313 %/mois, point mort 42,5 pb) ; Dirichlet (pénaliser les frais n'a rien donné).
- Calcul maison : avec une rotation de ~27 %/mois et un spread de 2 à 10 pb, les frais sont de l'ordre de 0,15 à 0,3 %/an. Ils sont donc **bien plus bas** que les excédents visés. Ce n'est pas là que se perd le signal.
- Changement concret : stress de coûts ×5 et ×10 (comme HRT Fig. 3) pour la mesure. Pénaliser la rotation avec dérive dans la perte.
- Gain en prédiction : **faible**. Gain de lecture honnête : moyen.

**#13 Signaux OSAP utilisés avant leur publication (170 signaux dès 2010)**
- Source : AIPM Tab. 11 (point-in-time : transformeur 4,57 → 3,79, MLP 4,31 → 3,68, linéaire BSV 3,60 → 2,61) ; JKP (alpha 0,45 → 0,31 %/mois après publication, soit −1/3) ; GKX (délais 1/4/6 mois).
- McLean & Pontiff (−58 %) : **hors corpus**. Je le cite seulement comme référence à chercher (cf. §8).
- Le point est important : c'est une **cause directe de l'écart IS/OOS**. Un signal publié après 2010 a des rendements 2013-2020 gonflés par l'anticipation.
- Changement concret : ajouter la **date de publication** de chaque signal OSAP (champ de documentation OSAP) et ne l'utiliser qu'après. Retirer les signaux dont la date de fin d'échantillon dépasse la date de décision.
- Gain : **moyen**, avec un fort impact sur le diagnostic (voir §2).

**#14 Secteur de repli = SIC actuel, TNIC prolongé**
- Source : A&H note 2 et Parsons (l'adresse actuelle de Compustat crée un biais d'anticipation ; avec 20 % d'erreur, l'effet tombe d'un tiers, avec 50 % il disparaît, Tab. 9) ; Barrot & Sauvagnat (corrigent 13-15 % des adresses par Infogroup). Kahle-Walkling : **hors corpus**.
- Changement concret : compter la part des lignes en repli (déjà journalisée dans `secteur_repli_sic_actuel`) et mesurer l'IR sans elles.
- Gain : **faible**.

**#15 Normalisation et règle PPO calculées sur des mois futurs**
- Source : DSR et PBO (la sélection répétée sur la validation devient un essai) ; Velay (IR Quotient et IR Trend à surveiller) ; AIPM et GKX (toujours entraînement passé seul). Aucune source locale ne quantifie cet effet.
- Changement concret : σ_c et la normalisation en fenêtre croissante sur le seul passé.
- Gain : aucun en prédiction. La règle fixe est **légèrement avantagée** dans les blocs : l'écart B − règle de +0,003 d'IR se lit dans ce contexte.

**#16 B : appris par actions tirées, évalué par l'espérance du mélange ; terme de drawdown**
- Source : HRT (seuil de confiance 0,58 comme abstention, §3) ; Ask the Expert (évaluation déterministe) ; Huang & Ontañón (le masque doit être gardé à l'évaluation, sinon dégradation) ; DT Tab. 3 (récompense −MDD > Sharpe) ; HRT éq. 6 (terme de drawdown 0,05) ; Pippas §5.2.4-5.2.5 (récompenses composites à normaliser) ; Hoque Fig. 2 (récompense simple vs façonnée : p = 0,120, fiabilité faible).
- Je ne trouve aucune source locale tranchant la question de l'espérance du mélange. Le principe général est que la politique évaluée doit être celle qui est apprise.
- Changement concret : évaluer aussi l'argmax et l'échantillon pour B, et reporter les trois.
- Gain : **faible**.

---

## 2. Pourquoi les scoreurs s'effondrent (IR 0,9-1,2 → 0,16-0,44)

| Hypothèse | Ce que dit la source | Preuve chiffrée | Applicable ici |
|---|---|---|---|
| **a. Décote hors échantillon normale** | AIPM Tab. 1 : tous les modèles s'aplatissent après 2002 | Transformeur 4,57 → 3,37 (−26 %), MLP 4,31 → 3,07 (−29 %), linéaire BSV 3,60 → 2,03 (−44 %). Avramov & He §5.2.4 : SR glissant en forte baisse après 2000, ≈ 1,2 fin 2023 | Oui : la décote attendue est de 25 à 45 %, pas 85 % |
| **b. Signaux utilisés avant leur publication** | AIPM Tab. 11 ; JKP | −17 % (transformeur), −15 % (MLP), −27 % (linéaire) ; alpha −1/3 après publication | Oui : gonfle surtout l'IS 2013-2020 (point 13) |
| **c. Sélection du meilleur de N essais** | DSR : SR0 = √V·((1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(Ne))) | Voir le calcul ci-dessous | Oui |
| **d. Bruit d'échantillon** | DSR (variance du SR) | Voir le calcul ci-dessous | Oui |
| **e. Sur-apprentissage d'un IR de fenêtre** | Velay : les agents mémorisent les gagnants ; IR Quotient ≈ 0,6 | IR Quotient (calcul maison, IR 2021-22 / IR 2013-20 de 01) : L 0,16, S 0,14, G **0,48** | Oui : G est au niveau de Velay, L et S bien en dessous |
| **f. Régime / marché agité** | FINSABER §7 : les stratégies actives ne battent pas l'achat-conservation en marché haussier ; BlindTrade App. D (Sharpe 0,69 contre 1,06 sur 2024-25 contre le résultat principal) ; HRT Tab. 6 (moins bien que le marché en 2020) ; Dirichlet §5 (tarification des caractéristiques très instable) | — | Partiellement (H2) |
| **g. Concentration / mégacaps** | AIPM Tab. 7 : Sharpe méga 1,84 / grandes 2,70 contre micro 4,42 ; GKX Fig. 7 : momentum et faible volatilité plus forts chez les grandes | — | Partiellement |
| **h. Biais de style (taille −, bêta +, momentum +)** | JKP (13 thèmes ; le thème « faible risque » a un poids significatif dans le portefeuille tangent) ; FINSABER Tab. 4 (meilleure sélection du composite : faible volatilité, SR 0,703) ; KTD-FIN Tab. 8 (les modèles ML chargent sur faible volatilité + momentum) | 03 §A4 : expositions actives −0,06 à −0,08 σ (taille), +0,04 à +0,08 σ (bêta), +0,06 à +0,07 σ (momentum) | Partiellement : ces expositions sont petites |

**Calculs maison (à vérifier)**
- *Sélection* : N = 22 scoreurs mesurés (01 §5). Avec un écart-type d'IR entre essais de ≈ 0,25 (IR par graine ± 0,19 à 0,31, 01 §1.4), SR0 ≈ 0,25 × (0,4228 × 1,69 + 0,5772 × 2,13) ≈ 0,25 × 1,94 ≈ **0,5**. L'IR 2013-2020 retenu (1,2) est donc gonflé de **≈ 0,4 à 0,6** par le simple choix du meilleur.
- *Bruit* : en validation, T = 24 mois, donc erreur type ≈ √(12/24) ≈ **0,7**. L'écart observé (1,2 → 0,2) vaut ≈ 1,4 erreur type. Après retrait de la décote attendue (~−30 %) et de la sélection (~−0,5), l'écart restant est de l'ordre de **1 erreur type** : pas statistiquement exceptionnel.
- *Style* : une exposition active de 0,06 σ avec une prime de 3 à 5 %/an par σ en long-short pèse ≲ 0,3 %/an. L'alpha de +2,3 %/an en échantillon ne vient donc pas surtout des biais de style : il vient de **paris sur quelques titres** (Apple, Home Depot, Disney…), ce qui correspond à « le mois tient à 1 à 3 titres » (03).

**Ce que cela implique**
1. Mesurer l'IR Quotient et l'IR Trend de Velay sur chaque scoreur : aucun des deux n'est calculé. Coût : nul.
2. Régression d'attribution façon Barra (KTD-FIN Tab. 4-5, éq. 1) : régresser les rendements actifs sur des rendements de facteurs, et pas seulement mesurer les expositions. Cela donne l'alpha de sélection net du style, en IS et en OOS.
3. Ne comparer le scoreur qu'à un comparateur à arbres et aux règles simples (faible volatilité, momentum, 1/N). KTD-FIN : LightGBM sur 9 variables fait aussi bien ou mieux que les LLM ; FINSABER : les règles simples battent les agents. `mesure.top_k` n'est utilisé nulle part (02 §4).

**Classement par gain attendu pour la prédiction**
- Filtre de publication OSAP (point 13) : **moyen**
- Plafond par titre (point 6) : **moyen**
- Moins de colonnes (point 8) : **moyen**
- Régime (hypothèse f) : **inconnu**

---

## 3. Pourquoi le PPO n'ajoute presque rien, et ce que dit la littérature

**Causes convergentes dans le corpus**

1. **RL = contrôle des frais, pas un signal.** BlindTrade §4.3 : le top-20 à parts égales sans RL a un turnover de 139 %/jour et un Sharpe de −1,17 après frais ; le RL ramène le turnover à 1,7 %/jour (Sharpe 1,08). Chez nous la rotation est de ~27 %/mois avec 2 à 10 pb de spread, donc les frais sont faibles (point 12). Il n'y a rien à contrôler.
2. **Repli sur la référence quand le signal est instable.** Dirichlet §5 et éq. 22 : une caractéristique n'influence durablement la politique que si son gradient est grand ET de signe stable. Résultat de l'article : agent ≈ 1/N, différence non significative (p de 0,82 à 0,998). Chez nous : B vaut +0,003 d'IR face à la règle (01 §4).
3. **Trop peu de données pour un algorithme gourmand.** Velay : ~2 500 points en 20 ans, IR Quotient ≈ 0,6, agents qui mémorisent les gagnants ; l'algorithme compte peu, la représentation beaucoup. Pippas §2.4 : en mensuel, les données sont rares, le PPO on-policy les jette après chaque mise à jour.
4. **Décision scalaire et exogène.** Voir point 4 : c'est un bandit contextuel à ~85 points avec 18 paramètres (B).
5. **Sensibilité faible par construction.** 03 §B5 : B ajoute ~12 % à la réaction de la règle (−0,016 contre −0,153 pour +1 σ de volatilité). Il vient de : trois niveaux fixes {0,6 ; 1 ; 1,3}, biais initial (0,1/0,8/0,1), l2 = 1e-2 vers l'initialisation, et un critère de sélection qui s'arrête sur KL. Le CUSUM n'a quasi aucun poids appris parce que l'alerte ne se déclenche qu'1 mois sur 85 et que S repart de 0 à chaque bloc.
6. **Le crash n'est pas dans l'apprentissage.** Le stress 2020 est exclu. DT (unité marché, −MDD) montre que le gain d'un contrôleur de marché apparaît quand l'échantillon contient 2008.

**Ce que la littérature locale recommande pour « RL superposé à un signal »**

| Piste | Source | Preuve | Changement concret | Gain attendu |
|---|---|---|---|---|
| RL hiérarchique avec couche de faisabilité (réduire/garder/renforcer) | HRT §3 éq. 2-6 (Sharpe 1,24 ± 0,06, QQQ 0,80) ; Pippas §9 (hiérarchique peu exploré) | Moins bien que le marché en 2020 ; 89 actions fixes | Notre B est un HLC à 3 niveaux global ; HRT le fait par actif, avec plafond 5 % et budget de turnover | **faible** |
| Contrôle du risque actif par récompense de drawdown | DT Tab. 3 (−MDD : MDD 22,6 % contre > 45 % avec Sharpe ou rendement) ; HRT éq. 6 | A+dd chez nous : aucun gain (01 §4) mais testé sans données de crise | Récompense = −(écart de suivi) ou −MDD relatif, entraînée sur des données longues avec crises | **moyen** (protection) / **faible** (IR) |
| Méta-contrôleur / choix entre options | LLM4Teach éq. 1 (π_T = Σ Pr(k) π_k) ; Slate-MDP (revue cyber §3) ; Act-Then-Measure (valeur de la mesure) | LLM4Teach : gain quand la récompense est rare (≤ 10 % de succès sans professeur) ; la nôtre est dense mais bruitée | B est déjà un mélange d'options fixes. Le gain de LLM4Teach ne se transpose pas : le problème ici est le bruit, pas la rareté | **faible** |
| RL off-policy comme comparateur | Pippas §2.4 : « en mensuel, les méthodes off-policy pourraient mieux utiliser des données rares » ; Top-K off-policy (Chen, correction π/β plafonnée à e³) | Aucune mesure financière | SAC sur log-poids ou sur m, comparateur d'algorithme dans l'ablation. Offline RL (CQL, IQL) : **hors corpus** | **inconnu** |
| Tirage aléatoire de mois plutôt que chaînes chronologiques | Dirichlet Fig. 3-4 : le tirage aléatoire fait mieux que l'ordre chronologique | Résultat sur 2000-2020, non répliqué | Nos chaînes de 12 mois (γ = 0,3) pourraient être remplacées par des épisodes d'un pas tirés au hasard. C'est de toute façon un bandit | **faible** |
| Données longues 1982-2023 avec crises | DT (apprentissage 1971-1999, test 2000-2018) ; AIPM (1963-2022) ; GKX (1957-2016) ; Velay (~2 500 points insuffisants) | DT : MDD divisé par ~2 | Plan « deuxième boucle » : appliquer au gérant, avec 1987, 1998, 2000-02, 2008 | **moyen** à **fort** (pour le contrôle du risque) |
| Augmentation / données synthétiques | Xia et al. 2026 (générateur conditionné par 46 séries FRED + adversaire macro, mono-actif, quotidien) ; Kuo et al. (marché virtuel : pas de gain sur grandes capitalisations) ; Carr-LdP (contrôle sur marche aléatoire) ; Terranova 2024 et NASimEmu (permutation d'identifiants, univers variés) ; Velay (univers de 20 actions tirées au hasard) | Aucun gain démontré en finance mensuelle | Univers tirés au hasard et permutation de l'ordre des titres à l'entraînement ; contrôle sur marche aléatoire. Pas de marché virtuel | **faible** |
| γ plus grand | BlindTrade γ = 0,99, HRT, LLM4Teach γ = 0,99 | — | Sans effet attendu si le problème est un bandit | **faible** |

---

## 4. Le GNN contre les GNN financiers publiés

**Notre GNN** : une moyenne par type de lien, concaténée à h dans un MLP, 1 saut, poids ≥ 0, porte linéaire d'attributs, pas d'attention par relation. ~57 k paramètres pour ~60 mois.

| Aspect | Ce qui est publié | Preuve chiffrée | Changement pour nous | Gain |
|---|---|---|---|---|
| **Relations hétérogènes** | Revue GNN §4.4 : agrégation intra-relation puis **inter-relation par attention** (éq. 6-7). Sun CIKM'24 : attention séparée par type de graphe (MGAN éq. 2-4). BlindTrade : GATv2 à 4 têtes, 2 couches, nœuds 394 → 128. R-GCN, HGT : **hors corpus** | BlindTrade : sans graphe, 0,62 ± 0,50 contre 1,40 (−0,78, la plus grosse perte). Sun : sans graphe, 34 % → 4,6 % sur SSE50 mais 88 % → 69,5 % sur NDX100 | Attention par relation (R-GCN/HGT) | **inconnu**. Notre ablation donne le GNN en dessous de la version sans graphe (IR −0,18, 30 graines). BlindTrade est un cas à 1 an de test |
| **Long seul** | DT Tab. 4 : sur CSI100 (short interdit), les types de graphe se valent ; graphe causal (PC) > industrie > corrélation sur DJIA/HSI | — | S'attendre à un gain plus faible du graphe en long seul | — |
| **Modèle « liens » à peu de paramètres** | AIPM §4.5.4 : A = I + Σ b_k L_k (K scalaires) | SR 3,90 (après 2002 : 2,60) contre 3,61 (2,14) pour BSV, et 4,78 (3,46) pour le transformeur. Les liens expliquent **18 %** de l'attention ; client/fournisseur quasi nul (0,27) ; taille (β 22,4) et liquidité dominent. Additif avec le transformeur (corrélation 59 %) | Remplacer les 22 canaux × 32 dimensions par **K scalaires appris** sur des matrices de liens normalisées, en plus d'une attention libre | **moyen** |
| **Signés** | Antón & Polk (actionnaires communs → retournement) ; Avramov & He Tab. 2 (Ψ à signes mixtes) ; Zhang IJCAI-25 (graphes de corrélation positif/négatif) ; Kudo et al. via Revue GNN §5.2-5.5 | Avramov & He : Ψ plein SR 2,21 contre 1,42 (diagonal) ; mais portefeuilles triés, long-short, sans coûts | Poids signés par type de lien. Chez nous les poids sont des rangs ]0, 1] (`panneau.py:1698-1716`) : le signe n'est porté que par le MLP | **moyen** à **faible** |
| **Temporels / dynamiques** | Revue GNN §4.5 : **EvolveGCN** (poids du GCN qui évoluent) ; Sun (dynamique = corrélation de Spearman recalculée) ; Zhang (mensuel) | Pas de comparaison chiffrée avec un réentraînement glissant | Notre réentraînement mensuel par démarrage à chaud joue déjà ce rôle ; comparer à un réentraînement complet (oubli catastrophique, revue cyber §5) | **inconnu** |
| **Hypergraphes** | **Hors corpus** | — | Références à chercher : STHAN-SR (Sawhney et al. 2021), Feng et al. 2019 (RSR) | **inconnu** |
| **Profondeur** | A&H Tab. 8 : liens indirects (niveau 2) dominants pour les actions peu couvertes (72 pb contre 15 pb) ; Barrot & Sauvagnat : propagation sur 2 sauts. Revue cyber §5 : sur-lissage au-delà de 1-2 couches sans attention | — | 2 sauts sur les seules relations clients/fournisseurs. Mais notre test `complet_blocs2` (2 blocs) donne IR +0,07 seulement | **faible** |
| **Arêtes manquantes** | A&H : analystes en commun = **seule** arête significative chez les grandes (IR 1,71, alpha 5 facteurs 1,19 %/mois pondéré). Parsons : même ville, **autre secteur** (garde sa force chez les grandes) | Notre liste de relations n'a **aucune arête analystes** (I/B/E/S payant). Notre groupe « ville » inclut le même secteur | Arête « ville, autre secteur », limitée à la moyenne du dernier mois des voisins | **faible** à **moyen** |
| **Rendement des voisins** | A&H Tab. 5 : chez les grandes, seul le rendement du dernier mois des actions liées reste significatif. Lee et al. Tab. 5 : interaction taille −0,588 pour un coefficient de base de 0,868. Cohen & Frazzini : le momentum client sur 12 mois n'est pas significatif chez les grandes. Barrot & Sauvagnat : absorbé en 21 jours | Chez nous : retirer les voisins aide (+0,41 pt/an, 30 graines) | Résultat **cohérent** avec la littérature. Ne garder que les rendements du dernier mois | — |

---

## 5. Portefeuille relatif à un indice

- **Budget de risque actif et dimensionnement** : Grinold & Kahn (alpha = IC × vol × score, √BR) sont **hors corpus** (`plan/08` l. 105). Local : `plan/00` l. 218 et `plan/09` l. 60, 391 en reprennent le principe sans le chiffrer. Chez nous, `libre` (m ∈ [−1, 4]) perd de 0,1 à 6,9 pt/an.
  - Changement concret : fixer m par une cible d'écart de suivi calculée avec l'IC mesuré.
  - Gain : **moyen**.
- **Neutralité de facteurs** : Zhang (plafond sectoriel + filtre de corrélation, MDD −10 % contre −15 % sans) ; notre neutralité sectorielle perd 1,43 pt/an. Aucune source locale sur la neutralité bêta ou taille. À tester : neutraliser seulement bêta et taille, laisser les secteurs libres.
  - Gain : **faible à moyen**.
- **Plafonds** : HRT (5 %/titre, turnover 0,20/jour), BlindTrade (top-20, η = 0,10), JKP (plafond au 80e centile NYSE). Voir point 6.
  - Gain : **moyen**.
- **Flottant / réplicat** : rien en local (point 5).
  - Gain : **inconnu**.
- **Comparateurs obligatoires** : FINSABER (achat-conservation, 1/N, règles simples) ; Zhang (règle gloutonne) ; KTD-FIN (arbres). Aucun n'est dans 01.
  - Gain : aucun en prédiction ; fort pour la lecture.

---

## 6. Protocole de mesure

- **DSR** : à calculer, avec le registre des essais. Notre N effectif ≥ 46 variantes (01 §5), plus les graines. SR0 augmente avec N et la variance des SR essayés ; `N ≈ ρ̂ + (1−ρ̂)·M`, non fiable quand M > T (DSR App. A.3). Ni DSR ni PBO ne sont calculés (02 §4, §7).
- **PBO / CSCV** : colonnes = configurations entraînées jusqu'au bout. Avec T = 85 mois, S = 16 blocs donne ~5 mois par bloc (PBO §4) ; N ≫ 10 est respecté. Limite : ne jamais s'en servir pour guider la recherche (PBO §5) et ne pas y mettre la validation 2021-2022 (CSCV permute passé/futur).
- **Tests multiples** : DSR (section hold-out) : validation utilisée 20 fois → 1 faux positif attendu. Notre 2021-2022 a été lue une seule fois, ce qui est bien. Mais le choix des 3 scoreurs a été fait sur 46 variantes en WF.
- **Walk-forward avec purge et embargo** : López de Prado ch. 7 et 12 : hors corpus. Local : AIPM et GKX font du walk-forward pur (passé seul). C'est ce que le PPO v2 n'a pas fait (point 3).
- **Nombre de graines** : AIPM 10 « au-delà aucun effet » ; BlindTrade 20 (20 gagnantes sur 20) ; Velay 5 ; PPO original 3 ; Terranova : indicateurs RLiable (moyenne interquartile + bootstrap, Agarwal 2021 hors corpus). Chez nous 30 (scoreurs) et 10 (PPO). C'est suffisant ; ce qui manque est le **bootstrap par bloc** et le test apparié.
- **Contrôle négatif** : BlindTrade (RankIC 0,015 → 0,0004) ; chez nous IR −0,27 ± 0,47 : à reproduire pour le PPO (permuter les notes en coupe, 10 tirages).
- **Monitoring** : IR Quotient et IR Trend de Velay. Pippas §8 : SR > 3 suspect. Contrôle de style (Barra, KTD-FIN). Alerte DeepPocket : poids quasi uniformes mais performance très différente de l'uniforme ⇒ recalculer le rendement à partir des poids journalisés.

---

## 7. Autres pistes locales non essayées

1. **Modèle « liens » à K scalaires** (AIPM §4.5.4, voir §4). Moins de paramètres, additif avec le transformeur.
2. **Scoreur appris sur un SDF long-short** puis converti en tilt long seul : AIPM entraîne long-short sans contrainte, nous apprenons directement le softmax relatif. Source : AIPM éq. 1-9. Gain : **inconnu**.
3. **Ensemble MLP + transformeur** : AIPM Tab. 4 (corrélation 76 %, tangente 0,60 + 0,37 : « virtue of ensemble complexity »). Notre `ens_hetero` (m_d32_lin50 + G) a donné −0,32 pt/an (01 §1.6). Gain : **faible**.
4. **Prévision du S&P agrégé** pour doser les liquidités : GKX Tab. 5 (R² mensuel 1,80 % avec NN3). Nos PPO avec liquidités ont perdu (`libre_long` : c de 30 à 56 %, 03 §B6). Gain : **faible**.
5. **Réduction de dimension par thèmes JKP** (13 thèmes) à la place de 398 colonnes. Gain : **moyen** (voir point 8).
6. **Attribution Barra complète** et comparateurs simples (§2, §5).
7. **Extension de la fenêtre** : AIPM Fig. 9 : 60/120/360 mois donnent le même classement. Nos tests : `sans_gnn_f120` IR 0,68 contre 0,78 (3 graines). Pas de gain attendu.
8. **Lazy Prices par section** (Cohen-Malloy-Nguyen Tab. VII : Facteurs de risque la plus forte) : déjà présent dans X (`similarite_10k_risques`). À confirmer qu'il n'est pas retiré par le nettoyage.

---

## 8. Classement par gain attendu pour la PRÉDICTION

| Rang | Piste | Gain | Preuve locale | Changement |
|---|---|---|---|---|
| 1 | Entraîner le gérant (et si possible le scoreur) sur 1982-2023 avec crises | **moyen à fort** (risque) | DT (1971-1999 → test 2000-2018), AIPM, GKX | Plan « deuxième boucle » ; récompense −MDD relatif |
| 2 | Filtrer les signaux OSAP par date de publication | **moyen** | AIPM Tab. 11 ; JKP | Champ « année de publication » par signal |
| 3 | Plafond par titre + budget d'écart de suivi + m calibré par l'IC | **moyen** | HRT, BlindTrade, JKP, Zhang ; nos `libre` | Plafond 2-3 pts ; m = TE cible/(IC·dispersion) |
| 4 | Réduire 398 → ~130 colonnes, couverture ≥ 70 %, drapeaux | **moyen** | AIPM §4.1 ; JKP (13 thèmes) | Seuil de manquants ; moyenne par thème |
| 5 | Graphe à K scalaires (A = I + Σ b_k L_k) + signes + attention libre | **moyen** | AIPM §4.5.4 | Remplacer le GNN à 57 k paramètres |
| 6 | Perte MSRR / MSE avec arrêt anticipé | **inconnu à moyen** | AIPM éq. 9 ; GKX | Essai à 3 graines puis 30 |
| 7 | Gérant : récompense de risque, off-policy en comparateur | **faible à moyen** | DT Tab. 3 ; Pippas §2.4 | SAC, −MDD |
| 8 | Arête « ville, autre secteur » ; rendement voisin du dernier mois seul | **faible à moyen** | Parsons Tab. 7 ; A&H Tab. 5 | Relation ajoutée |
| 9 | Interactions macro, coûts réalistes, SIC historique, embargo | **faible** | GKX ; BlindTrade ; Parsons | — |
| — | Réplicat IWF exact ; hypergraphes ; offline RL | **inconnu** | **aucune source locale** | Voir ci-dessous |

**Mesure (gain de fiabilité, pas de prédiction)** : DSR + PBO ; IR Quotient/Trend ; walk-forward ancré pour le gérant ; contrôle négatif PPO ; test apparié par bloc ; Barra ; comparateurs à arbres et règles simples.

---

## 9. Ce qui reste inconnu, et références à chercher (sans les télécharger)

Absents du corpus local, donc non tranchés :
- erreur de suivi d'un réplicat capitalisation × flottant face aux poids S&P réels (point 5) ;
- ampleur du biais de radiation (Shumway 1997) et du SIC actuel (Kahle & Walkling 1996) ;
- purge, embargo et CPCV (López de Prado 2018, chap. 7 et 12) ;
- volatility-managed appliqué au risque ACTIF (point 4) ;
- GNN hétérogènes à attention (R-GCN, HGT) et hypergraphes ;
- offline RL ;
- imputation apprise et IPCA.

Références à chercher :
1. Moreira & Muir 2017, *Volatility-Managed Portfolios* (JF), et Cederburg, O'Doherty, Wang & Yan 2020, *On the Performance of Volatility-Managed Portfolios* (JFE).
2. López de Prado 2018, *Advances in Financial Machine Learning*, chap. 7 (validation croisée purgée) et chap. 12 (CPCV) ; Grinold & Kahn 2000, *Active Portfolio Management*.
3. McLean & Pontiff 2016, *Does Academic Research Destroy Stock Return Predictability?* (JF) ; Freyberger, Neuhierl & Weber 2020, *Dissecting Characteristics Nonparametrically* (RFS) ; Kelly, Pruitt & Su 2019, *Characteristics Are Covariances* (IPCA).
4. Schlichtkrull et al. 2018 (R-GCN) ; Hu et al. 2020 (HGT) ; Feng et al. 2019 (*Temporal Relational Ranking for Stock Prediction*) ; Sawhney et al. 2021 (STHAN-SR) pour les hypergraphes.
5. S&P Dow Jones Indices, *S&P U.S. Indices Methodology* ; Petajisto 2010.

**Limites de ce rapport**
- Je me suis appuyé sur les notes de lecture, pas sur une relecture des PDF.
- Les calculs « maison » ne viennent d'aucune source : erreur type √(12/T), SR0 du DSR avec N = 22 et écart-type supposé 0,25, frais 0,15 à 0,3 %/an, IR Quotient, et l'argument du bandit contextuel. Ils servent à fixer des ordres de grandeur.
- Je n'ai vérifié ni le code ni les données des tableaux de 01 et 03.

confiance : moyenne — lecture complète de 01, 02, 03, des notes de lecture, de plan/07 et plan/08, mais sans relecture des PDF (références par § / Tab., aucun numéro de page) ; plusieurs gains sont des paris raisonnés ou des calculs maison, car aucune source ne traite un portefeuille long seul mensuel de mégacapitalisations net de frais.