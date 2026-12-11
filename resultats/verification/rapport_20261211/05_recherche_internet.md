# 05 — Recherche internet : état de l'art sur les 16 choix fragiles et l'effondrement 2021-2022

Rédigé le 11/12/2026 à la demande explicite de l'utilisateur (recherche internet autorisée ce jour). Lecture de pages
publiques seulement (moteur de recherche + lecture de résumés et de pages) ; **rien n'a été téléchargé dans le projet** ;
aucune requête ne contenait de nom de personne, de projet ni de chemin. Aucun mois ≥ 2021 n'a été recalculé : les chiffres
2021-2022 du modèle sont ceux, lus une fois, de `01_inventaire_variantes.md`.

## 0. Comment lire ce document

- **Niveau de preuve** : **A** = revue de premier rang en finance (JF, JFE, RFS, MS) avec test hors échantillon, ou
  résultat reproduit par un tiers ; **B** = revue ou conférence sérieuse, ou document de travail NBER/SSRN très cité, non
  reproduit ; **C** = prépublication arXiv, mémoire, note d'un gérant (intérêt commercial possible) ; **D** = annoncé
  seulement (abrégé, résumé secondaire) sans chiffre vérifié.
- **Reproduit / annoncé** : « reproduit » seulement si un tiers (ou un banc d'essai public multi-graines) a refait le calcul.
  Tout le reste est « annoncé ».
- **Vérifié ici / de mémoire** : les chiffres marqués *(vérifié)* ont été lus pendant la recherche (abrégé, page de
  l'auteur, résumé fiable) ; ceux marqués *(de mémoire)* viennent de ma connaissance de l'article et **doivent être revérifiés**
  avant d'être cités dans le plan.
- **Gain attendu pour la PRÉDICTION** = effet probable sur l'excédent/IR hors échantillon (2021-2022 et au-delà) du
  scoreur + portefeuille, pas sur le confort du protocole. **Fort** = peut changer le signe ou l'ordre de grandeur de l'IR de
  validation ; **moyen** = quelques dixièmes d'IR ou robustesse nettement meilleure ; **faible** = marginal ; **inconnu**.
- Références déjà présentes dans `etat_art/` : signalées **[local]**.

Rappel des constats du modèle (01, 02, 03) qui orientent la recherche : IR 0,9-1,2 en 2013-2020 contre 0,16-0,44 en
2021-2022 ; part active ½Σ|w−w_idx| ≈ 36 % (très élevée pour une gestion indicielle améliorée) ; nombre effectif de
titres 75 contre 123 pour l'indice ; surpondération d'Apple, du momentum et du bêta, sous-pondération des mégacaps, de la
faible volatilité et de l'énergie ; PPO ≈ règle de volatilité (m = 0,94-1,09 × la règle).

---

## 1. Synthèse : pistes classées par gain attendu pour la prédiction

| rang | piste | choix fragiles visés | gain attendu | preuve | reproduit ? |
|---|---|---|---|---|---|
| 1 | **Neutraliser les paris non voulus et fixer un budget de risque actif** (bêta, taille/mégacaps, momentum, secteur ; erreur de suivi cible ; plafonds) | 6, 2, 4 | **fort** | A/B (Clarke-de Silva-Thorley 2002 ; Avramov-Cheng-Metzker 2023 ; Grinold 1994 ; 2022 = rotation valeur/énergie/faible vol.) | principes reproduits ; effet sur notre modèle inconnu |
| 2 | **Changer d'objectif ou le régulariser fortement** : rendement résiduel (MSE/rang) + construction séparée, ou Sharpe avec rétrécissement à la Kozak-Nagel-Santosh / aversion au risque comme régulariseur | 1 | **fort** | A (Kozak et al. 2020 ; Simon-Weibels-Zimmermann 2026 ; Jensen-Kelly-Malamud-Pedersen 2024) ; C pour les pertes Sharpe pures | partiellement |
| 3 | **Plus de données d'entraînement** : univers plus large que le S&P 500 (grandes et moyennes capitalisations), historique 1982+, fenêtre longue ou adaptative | 1, 8, 9 | **fort à moyen** | A/B (Gu-Kelly-Xiu 2020 ; Choi-Jiang-Zhang ; Capponi et al. 2025) | GKX reproduit par plusieurs équipes |
| 4 | **Combiner les graines en moyenne des notes brutes, puis calibrer l'échelle** (α = IC·σ·z, erreur de suivi cible) | 2 | **moyen** | B (Grinold 1994 ; énigme de la combinaison de prévisions) | oui (énigme de combinaison) |
| 5 | **Abandonner le PPO comme gérant d'intensité ; le remplacer par une règle causale sur le risque ACTIF** (vol. réalisée de l'excédent, à la Barroso-Santa-Clara) | 4, 15, 16 | **moyen** (surtout : arrêter de payer de la variance) | A (Cederburg et al. 2020 ; Barroso-Santa-Clara 2015 ; DeMiguel et al. 2024) | Cederburg = réplication négative de Moreira-Muir |
| 6 | **Protocole anti-sur-apprentissage** : CPCV + PBO + Sharpe dégonflé, compteur d'essais, seuil t ≥ 3 ; mois minimum calculés | 3, 15 | **moyen indirect** (évite de retenir de fausses variantes) | A/B (Bailey-López de Prado ; Harvey-Liu-Zhu 2016 ; Arian et al. 2024) | oui |
| 7 | **Graphe : remplacer/compléter le GNN par des caractéristiques « rendement des voisins » par type de lien ; R-GCN à base partagée ou attention par relation si on garde un GNN** | 7 | **moyen à faible** | A pour les effets de voisins (Ali-Hirshleifer 2020) ; B/C pour les GNN (banc Qlib) | banc Qlib multi-graines = reproduit |
| 8 | **Coûts réalistes et pénalité de rotation dans la perte** (rotation avec dérive) | 12 | **moyen** (net) | A (Jensen et al. ; Frazzini-Israel-Moskowitz 2018 ; Novy-Marx-Velikov 2016) | oui |
| 9 | **Conditionner le scoreur au régime** (interactions caractéristiques × macro, porte « marché » à la MASTER) | 9 | **inconnu à moyen** | A (Gu-Kelly-Xiu 2020 ; Chen-Pelger-Zhu 2024) ; B (MASTER, AAAI 2024) | non pour notre cadre |
| 10 | **Imputation : indicateur de manque par colonne + imputation conditionnelle** | 8 | **faible à moyen** | A (Freyberger et al. 2025 ; Bryzgalova et al. 2025) | partiellement contesté |
| 11 | Augmentation de données / bruit injecté / données synthétiques | 1 | faible à inconnu | C | non |
| 12 | Modèles de fondation de séries temporelles, LLM pour choisir les titres | — | faible (risque de fuite élevé) | C ; critiques B | critiques reproduites |
| 13 | Corrections de biais (radiation, SIC actuel, datation OSAP, embargo d'une nuit) | 10, 11, 13, 14 | faible (mais à faire pour l'honnêteté de la mesure) | A | oui |

**Lecture d'ensemble.** La littérature la plus solide converge sur trois messages qui collent à nos symptômes :
(i) les gains des modèles ML d'actions **se concentrent dans les petites capitalisations, les positions extrêmes et les
périodes agitées**, et s'effondrent sur les grandes capitalisations et après coûts (Avramov-Cheng-Metzker 2023 ; Li-Rossi-Yan-Zheng
2025 ; Cakici et al.) — or notre univers est le S&P 500 ; (ii) **les surcouches de timing de volatilité ne battent pas
de façon fiable l'absence de timing quand on les rend réellement causales** (Cederburg et al. 2020), ce qui explique que
le PPO n'apporte presque rien ; (iii) **2021-2022 a été une rotation brutale momentum → valeur/énergie/faible volatilité**,
exactement à l'opposé des paris structurels de notre modèle (03 : surpondère momentum et bêta, sous-pondère faible
volatilité et énergie). La piste n° 1 (neutraliser ces paris) est donc la plus directement liée à la chute de validation.

---

## 2. Effondrement hors échantillon des modèles ML d'actions après 2020 (thème 2)

### 2.1 Les gains ML se concentrent dans les petites capitalisations et disparaissent sous contraintes économiques
- **Avramov, Cheng, Metzker (2023)**, « Machine Learning vs. Economic Restrictions: Evidence from Stock Return
  Predictability », *Management Science* 69(5) : 2587-2619. https://doi.org/10.1287/mnsc.2022.4449 —
  *(vérifié, abrégé)* : la rentabilité des signaux d'apprentissage profond est « considérablement atténuée » quand on exclut
  les microcapitalisations, les titres en détresse ou les périodes de forte volatilité ; elle se détériore avec des coûts de
  transaction raisonnables à cause d'une rotation élevée et de positions extrêmes. Les signaux restent rentables côté long et
  sur les années récentes, avec un faible risque baissier. Période : échantillon CRSP jusqu'aux années 2010.
  **Implication** : notre univers (S&P 500, long seulement, autour de l'indice) est précisément celui où l'avantage ML
  est le plus faible ; un IR de 1,2 en 2013-2020 sur des mégacaps est donc a priori suspect d'être en partie de la chance
  ou un pari factoriel. **Preuve A, annoncé (non reproduit par un tiers à ma connaissance).**
- **Li, Rossi, Yan, Zheng (2025)**, « Machine learning from a "Universe" of signals: The role of feature engineering »,
  *Journal of Financial Economics* 172, 104138. https://ideas.repec.org/a/eee/jfinec/v172y2025ics0304405x25001461.html —
  *(vérifié, abrégé et version de travail)* : stratégies ML **en temps réel** construites sur ~18 000 signaux comptables :
  performance positive et significative mais « considérablement plus faible » que celle des études fondées sur des anomalies
  publiées, **surtout en portefeuilles pondérés par la capitalisation** ; le choix a priori des signaux (anomalies déjà
  publiées) gonfle les gains attendus. **Implication** : nos 398 colonnes viennent en grande partie d'anomalies publiées
  (OSAP/JKP) → même biais de sélection a posteriori (voir aussi choix 13). **Preuve A.**
- **Cakici, Fieberg, Metko, Zaremba** (plusieurs articles, dont « Machine learning goes global », *J. Economic Dynamics
  and Control* 155, 2023) — *(résumé secondaire, D)* : quand les tests sont restreints aux grandes capitalisations,
  l'excédent ML tombe dans une fourchette de −3,66 % à −0,36 % (chiffre rapporté par un résumé, journal exact non
  confirmé). **Preuve C/D.**
- **Gu, Kelly, Xiu (2020)**, « Empirical Asset Pricing via Machine Learning », *RFS* 33(5) : 2223-2273 **[local]**.
  *(vérifié)* : R² mensuel hors échantillon 0,40 % (NN3) contre −3,46 % (MCO) sur 1987-2016 ; décile long-court pondéré
  par la capitalisation Sharpe 1,35 (version de travail). *(de mémoire)* : la prévisibilité est nettement plus faible
  sur le sous-échantillon des 1 000 plus grandes capitalisations, et les résultats sont des moyennes d'**ensembles de
  10 réseaux** initialisés différemment. **Preuve A, reproduit** (nombreuses réplications, ex. Leippold-Wang-Zhou 2022
  en Chine).

### 2.2 Déclin récent documenté
- **Prépublication « Forecasting stock return distributions around the globe with quantile neural networks »**
  (arXiv 2408.07497, 2024) — *(vérifié, extrait)* : le rendement long-court de l'échantillon **liquide** américain passe de
  2,35 %/mois (1995-2018) à 1,81 %/mois (2019-2023). **Preuve C**, mais cohérent avec le reste.
- **McLean, Pontiff (2016)**, « Does Academic Research Destroy Stock Return Predictability? », *JF* 71(1) : 5-32.
  *(de mémoire, abrégé)* : sur 97 prédicteurs, rendements 26 % plus faibles hors échantillon et 58 % plus faibles après
  publication ; *(vérifié)* : borne inférieure de l'effet publication ≈ 32 %. **Preuve A, reproduit** (Jensen-Kelly-Pedersen
  2023 trouvent que la plupart des facteurs se répliquent mais avec rétrécissement **[local]**).
- **Jensen, Kelly, Pedersen (2023)**, « Is There a Replication Crisis in Finance? », *JF* 78(5) : 2465-2518 **[local]** —
  *(vérifié)* : 153 facteurs, 93 pays ; ~82-85 % se répliquent ; thèmes **taille, investissement, rentabilité** les plus
  faibles. **Preuve A, reproduit.**
- **Timmermann et coauteurs**, « Overhyped? Can Machine Learning Models Reliably Predict Stock Returns? » (séminaire HKU,
  document de travail) — *(vérifié, abrégé)* : le choix de la grille d'hyperparamètres « garantit presque » de bons ou de
  mauvais résultats hors échantillon. **Implication** : nos 7-8 familles × variantes testées sur les mêmes 85 mois sont
  exposées à ce biais (voir §8). **Preuve B, annoncé.**

### 2.3 Ce qui s'est passé en 2021-2022 (faits de marché)
- Rotation momentum → valeur du 9/11/2020 (annonce du vaccin) : chute d'un jour du facteur momentum décrite comme
  « sans précédent » (S&P Global Market Intelligence, notes de recherche 2021) ; en 2021, la corrélation valeur/momentum,
  négative depuis 25 ans, s'inverse (Man Group, 2022). **Preuve C (notes de gérants).**
- 2022 : **valeur, rendement et faible volatilité** en tête (FTSE Russell, « Factor recap 2022 ») ; l'énergie porte la
  valeur et le momentum de 2022 et pénalise la faible volatilité et la rentabilité (CFA Institute, Enterprising Investor,
  mars 2023) ; la qualité est pénalisée par le krach de la tech. https://www.lseg.com/en/insights/ftse-russell/factor-recap-2022-providing-ballast-whipsawing-markets
  ; https://blogs.cfainstitute.org/investor/2023/03/31/will-factor-performances-comeback-persist/ **Preuve C.**
- Concentration : **Russell Investments (2024)** — le gérant actif médian « grandes capitalisations » a sous-performé le
  Russell 1000 de 90 pb/an sur les périodes de 3 ans où la concentration de l'indice était la plus forte depuis 1999 ;
  **Vanguard** : ne pas détenir les 10 plus grandes valeurs coûtait 8,6 points en 2024 ; **GMO (2024, « Magnificently
  Concentrated »)** : les gérants long seulement ont presque toujours un biais contre les plus grandes valeurs ; depuis
  1957, les 10 plus grandes du S&P 500 ont sous-performé les 490 autres de 2,4 %/an (les « 7 magnifiques » étant
  l'exception). **Preuve C (intérêt commercial), mais concordant.**

**Implication pour nous.** Nos paris structurels (03) sont : + momentum, + bêta, + Apple, − mégacaps, − faible volatilité,
− énergie. En 2021-2022, faible volatilité et énergie gagnent, le momentum est chahuté, le bêta perd en 2022 : chacun de nos
paris non voulus est du mauvais côté. **Hypothèse forte** (à tester sur l'entraînement, sans relire 2021-2022) : une part
importante de l'IR 2013-2020 est une prime factorielle momentum/bêta d'une décennie favorable (2013-2020 = marché haussier
à faible dispersion, mégacaps tech gagnantes), pas une sélection de titres. Test proposé : régresser l'excédent mensuel
2013-2020 sur les rendements des facteurs (marché, taille, valeur, momentum, BAB/faible vol., rentabilité) et sur
l'écart secteur ; si l'alpha résiduel tombe sous IR 0,4, la piste n° 1 devient prioritaire.

### 2.4 Remèdes publiés contre l'effondrement
1. Neutraliser les expositions factorielles du portefeuille actif (§6).
2. Entraîner sur plus de données et plus de régimes (§9).
3. Rétrécir fortement l'objectif (§3) et combiner beaucoup de modèles simples (§4).
4. Évaluer les stratégies en temps réel (signaux choisis sans connaître leur publication) : Li-Rossi-Yan-Zheng 2025.
5. Accepter un IR cible plus modeste : pour un « enhanced index » sur grandes capitalisations, la littérature fixe des
   attentes de l'ordre de 0,3-0,6 d'IR (ordre de grandeur de la grille d'objectifs de l'utilisateur).

---

## 3. Perte directe sur le Sharpe/IR : sur-apprentissage et régularisations (thème 3 ; choix 1)

| référence | résultat chiffré | période test / OOS | implication |
|---|---|---|---|
| **Zhang, Zohren, Roberts (2020)**, « Deep Learning for Portfolio Optimization », *J. Financial Data Science* (référence de mémoire) ; et « A Universal End-to-End Approach to Portfolio Optimization via Deep Learning », arXiv 2111.09170 | Sharpe directement optimisé sur 4 ETF d'indices, bons résultats annoncés *(vérifié : abrégé)* | quelques actifs seulement ; **C**, annoncé | ne transpose pas à 500 titres × 60 mois |
| **Lim, Zohren, Roberts (2019)**, « Enhancing Time Series Momentum Strategies Using Deep Neural Networks », *JFDS* ; arXiv 1904.04912 | perte Sharpe, 88 contrats à terme : Sharpe > 2× les méthodes classiques sans coûts ; l'avantage disparaît vers 2-3 pb de coûts ; **pénalité de rotation dans la perte** *(vérifié)* | 1995-2015 environ ; **B/C** | la perte Sharpe marche avec beaucoup de pas de temps (journalier) et une pénalité de rotation ; nous avons ~60 points mensuels |
| **Maggiolo, Szehr**, *Journal of Risk Model Validation* (risk.net, node 7957638) | ~30 modèles de réseaux pour l'optimisation de portefeuille évalués par CSCV : **aucun** ne bat de manière constante la variance minimale sans vente à découvert (Sharpe, équivalent certain) *(vérifié, résumé)* | multiples périodes de test ; **B** | **mise en garde directe** contre notre choix 1 |
| **prépublication 2607.00475** (2026), « End-to-End Parametric Portfolio Policies for Cross-Asset Futures Timing: When Do AI Models Beat Simple Rules? » | les politiques neuronales apprennent et **sur-apprennent** leurs fenêtres ; les caractéristiques ajoutées améliorent l'ajustement mais pas le hors échantillon *(vérifié, extrait)* | **C** | diagnostic : bon ajustement + mauvais OOS = signal faible/sur-appris, pas manque de capacité |
| **Simon, Weibels, Zimmermann**, « Deep Parametric Portfolio Policies », *Management Science* (en ligne 03/06/2026), doi 10.1287/mnsc.2025.00721 | +43 à +102 pb/mois d'équivalent certain par rapport aux politiques linéaires ; **l'aversion au risque agit comme régulariseur qui limite la complexité** *(vérifié)* | CRSP, long historique ; **A**, annoncé | utiliser une **utilité moyenne-variance avec aversion élevée** plutôt qu'un ratio (le ratio est invariant d'échelle donc mal régularisé) |
| **Brandt, Santa-Clara, Valkanov (2009)**, « Parametric Portfolio Policies », *RFS* 22(9) *(de mémoire)* | poids = indice + θ·caractéristiques, θ estimé par utilité ; 3 caractéristiques suffisent | **A, reproduit** | notre architecture « softmax(log w_idx + note) » en est une version non linéaire ; la version linéaire à quelques paramètres est le bon témoin |
| **Kozak, Nagel, Santosh (2020)**, « Shrinking the Cross-Section », *JFE* 135(2) : 271-292 | SDF estimé avec un a priori qui **rétrécit les composantes principales de faible variance** ; pénalité fondée sur le Sharpe² maximal impliqué ; force choisie par validation croisée *(vérifié)* | 1963-2017 ; **A, reproduit** | si l'on garde un objectif « Sharpe », il faut une pénalité de type KNS (ridge sur les poids du SDF dans la base des CP), pas seulement AdamW 0,1 |
| **Kelly, Malamud, Zhou (2024)**, « The Virtue of Complexity in Return Prediction », *JF* 79(1) : 459-503 | Sharpe hors échantillon croissant avec la complexité **à condition d'un rétrécissement ridge** ; théorie *(vérifié)* | marché agrégé ; **A**, débattu (critiques sur la dépendance au rétrécissement et à la fenêtre courte) | la complexité aide seulement avec un ridge fort ; notre 22 k-57 k paramètres sans ridge explicite sur la sortie est l'inverse |
| **Didisheim, Ke, Kelly, Malamud**, « APT or "AIPT"? », NBER w33012 (2024-2025) | modèle complexe : erreurs d'évaluation −54,8 % vs FF6 (fenêtre 360 mois) *(vérifié)* | **B** | ces gains utilisent **360 mois** d'entraînement, pas 36-60 |
| **Kelly, Kuznetsov, Malamud, Xu (2025)**, « Artificial Intelligence Asset Pricing Models », NBER w33351 **[local]** | transformateur dans le SDF ; fortes baisses d'erreurs d'évaluation *(vérifié, abrégé)* | **B**, annoncé | notre perte IR est l'analogue « actif » du SDF d'AIPM, mais AIPM s'entraîne sur des décennies et tout l'univers CRSP |
| **Chen, Pelger, Zhu (2024)**, « Deep Learning in Asset Pricing », *MS* 70(2) : 714-750 | SDF par GAN + états macro ; Sharpe OOS 2,6 vs 1,7 (linéaire) dans une version arXiv *(vérifié, chiffres variables selon version)* | 1967-2016 ; **A**, annoncé | même famille d'objectif ; entraîné sur 20 ans, univers complet |
| **Cong, Tang, Wang, Zhang**, « AlphaPortfolio », NBER w35195 (version 2026) | Sharpe OOS > 2, alpha > 13 % avec rééquilibrage mensuel *(résumé secondaire)* | **B/D** ; univers complet avec petites capitalisations | gains concentrés là où nous ne sommes pas |
| **Jensen, Kelly, Malamud, Pedersen**, « Machine Learning and the Implementable Efficient Frontier », SSRN 4187217 (2022-2024) | apprendre **directement les poids avec les coûts dans l'objectif** bat « prévoir puis optimiser » ; les méthodes sans coûts ont des frontières nettes qui se replient *(vérifié, abrégé)* | **B/A** (AQR, Yale) | justifie l'objectif économique **si** les coûts sont réalistes et la rotation avec dérive est dans la perte (choix 12) |
| **Poh, Lim, Zohren, Roberts (2021)**, « Building Cross-Sectional Systematic Strategies by Learning to Rank », arXiv 2012.07149 / *JFDS* | pertes de classement (listwise) : Sharpe ≈ ×3 vs « régresser puis classer » sur momentum en coupe *(vérifié)* | **C**, annoncé | une perte de **rang** (ListNet/LambdaRank) est un substitut plus stable que l'IR d'une fenêtre |

**Taille d'échantillon et bruit de l'objectif (calcul, pas une source).** Erreur type d'un IR annuel estimé sur T années ≈
√((1 + IR²/2)/T) (Lo 2002, *FAJ* 58(4), *de mémoire*). Sur 5 ans (60 mois) : ≈ 0,45-0,55. La perte donne donc au gradient
une cible dont l'écart-type est du même ordre que l'IR visé : le réseau apprend essentiellement du bruit de fenêtre, et le
démarrage à chaud accumule ce bruit. Avec une perte **par titre-mois** (MSE ou rang du rendement résiduel), on a
~500 × 60 = 30 000 observations au lieu d'une seule valeur scalaire.

**Recommandation concrète (gain fort, preuve A/B).** Garder l'IR comme **mesure**, pas comme seule **perte** :
(a) perte principale = MSE ou perte de rang sur le rendement **résiduel** (excédent sur l'indice, éventuellement
neutralisé secteur/bêta) par titre-mois ; (b) construction du portefeuille séparée et calibrée (piste n° 1 et 4) ;
(c) si l'on tient à une perte de portefeuille : utilité moyenne-variance active avec forte aversion (Simon et al.) ou
pénalité KNS, coûts et rotation avec dérive inclus, et **comparer à la politique paramétrique linéaire de Brandt et al. à
3-10 caractéristiques** (témoin minimal).

---

## 4. Combinaison des graines et taille des paris (choix 2)

- **Grinold (1994)**, « Alpha is Volatility times IC times Score », *J. Portfolio Management* 20(4) ; Grinold & Kahn,
  *Active Portfolio Management* (2e éd., 2000). Règle α = σ_résiduelle × IC × z ; c'est la méthode standard (MSCI Barra,
  « Converting scores into alphas » https://www.msci.com/documents/10199/1645561/PI_Converting_Scores_Into_Alphas.pdf).
  *(vérifié, résumé)*. **Preuve B (pratique de l'industrie), reproduit dans les manuels.**
- **Clarke, de Silva, Thorley (2002)**, « Portfolio Constraints and the Fundamental Law of Active Management », *FAJ*
  58(5) : 48-66 ; IR = TC × IC × √N. Exemple : rotation limitée à 50 %/an → TC 0,73 ; + interdiction de vente à découvert
  + neutralité de capitalisation → TC 0,3 ; TC usuels 0,3-0,8 *(vérifié)*. **Preuve A/B, reproduit** (Clarke et al. 2005
  vérifient sur deux portefeuilles indexés S&P 500 : écart < 1 pb/mois).
- **Énigme de la combinaison de prévisions** : la moyenne simple bat les pondérations estimées (Stock & Watson 2004 ;
  Rapach, Strauss, Zhou 2010, *RFS* 23(2) : 821-862 ; Claeskens et al., « The forecast combination puzzle », *Int. J.
  Forecasting* 2016) *(vérifié)*. **Preuve A, reproduit.**
- **Banc Qlib** (Microsoft, résultats moyens ± écart-type sur **20 graines**) : l'écart-type de l'IR entre graines atteint
  0,2-0,4 pour les réseaux (ex. MLP Alpha158 : 1,14 ± 0,23 ; TRA 1,08 ± 0,35) *(vérifié)*.
  https://github.com/microsoft/qlib/blob/main/examples/benchmarks/README.md **Preuve B, reproductible.**

**Implication.** (1) Notre z-score par graine puis moyenne détruit l'échelle et rend m = 1 sans sens. Il vaut mieux
**moyenner les notes brutes** (ou les poids) des graines, puis **recalibrer une seule fois** l'échelle pour viser une
erreur de suivi ex ante (ex. 2-3 %/an) : z_comb = moyenne/écart-type en coupe, α = IC_estimé × σ_résiduelle × z_comb, et
m choisi pour que TE_ex_ante = cible. (2) Le désaccord entre graines est une information (incertitude) : la littérature
d'ensembles le traduit en rétrécissement (multiplier α par la part de variance commune), pas en z-score. (3) 30 graines
suffisent largement (le gain marginal au-delà de 10-20 est faible sur Qlib) ; il vaut mieux dépenser le calcul en
**modèles différents** (linéaire + arbres + réseau) qu'en graines (DoubleEnsemble, meilleur du banc Alpha158 CSI300 :
IR 1,34 contre 1,02 pour LightGBM seul). **Gain moyen, preuve B.**

---

## 5. Gérant RL superposé au signal, règles de volatilité (thème 5 ; choix 4, 15, 16)

### 5.1 Règles de volatilité : ce qui tient hors échantillon
| référence | résultat | OOS ? | preuve |
|---|---|---|---|
| **Moreira, Muir (2017)**, « Volatility-Managed Portfolios », *JF* 72(4) *(de mémoire)* | alphas positifs des facteurs gérés par la volatilité | régression de couverture, non implémentable telle quelle | A |
| **Cederburg, O'Doherty, Wang, Yan (2020)**, « On the performance of volatility-managed portfolios », *JFE* 138(1) : 95-117 | sur **103 stratégies**, les versions réellement implémentables en temps réel ont en général **un Sharpe et un équivalent certain inférieurs** à la stratégie non gérée ; cause : instabilité des régressions *(vérifié)* | oui, c'est la réplication en temps réel | **A, réplication négative** |
| **Barroso, Detzel (2021)**, *JFE* *(de mémoire ; cité par DeMiguel et al.)* | les portefeuilles gérés par la volatilité ne survivent pas aux coûts | oui | A |
| **Barroso, Santa-Clara (2015)**, « Momentum Has Its Moments », *JFE* 116(1) : 111-120 | momentum géré par sa **propre** variance réalisée : Sharpe 0,53 → 0,97, krachs quasi supprimés *(vérifié)* | reproduit souvent | **A, reproduit** |
| **DeMiguel, Martín-Utrera, Uppal (2024)**, « A Multifactor Perspective on Volatility-Managed Portfolios », *JF* 79(6) : 3859-3891 | portefeuille multifacteur conditionnel : Sharpe net OOS **+13 %** vs non conditionnel *(vérifié)* | oui, net de coûts | A |
| **Wang, Yan (2021)**, *J. Banking & Finance* | volatilité **baissière** meilleure que volatilité totale OOS (9 facteurs, 94 anomalies) *(vérifié, résumé)* | oui | A/B |
| **Harvey, Hoyle, Korgaonkar, Rattray, Sargaison, Van Hemert (2018)**, « The Impact of Volatility Targeting », *JPM* 45(1) : 14-33 | actions américaines 1926-2016 : Sharpe 0,40 → 0,48-0,51 ; vol. de la vol. 4,6 % → 1,8 % ; effet nul pour obligations/devises/matières *(vérifié, résumé)* | long historique | B |
| **Asness, Chandra, Ilmanen, Israel (2017)**, « Contrarian Factor Timing is Deceptively Difficult », *JPM* | le timing des facteurs par la valorisation n'améliore pas de façon économique le Sharpe *(vérifié)* | oui | B |
| **Haddad, Kozak, Santosh (2020)**, « Factor Timing », *RFS* 33(5) *(de mémoire)* | timing des **composantes principales** des anomalies par leurs ratios valeur : gain notable de Sharpe | OOS annoncé | A, annoncé |

**Implication (gain moyen).** Notre règle fixe module m par la **volatilité du marché** (σ_cible / vol_sp_1m). La
littérature qui tient (Barroso-Santa-Clara, Daniel-Moskowitz 2016 *JFE* « Momentum Crashes » *de mémoire*) gère une
stratégie long-court par **sa propre** volatilité ; pour nous l'analogue est **la volatilité réalisée de l'excédent actif**
(ou l'erreur de suivi ex ante du modèle de risque), pas celle du S&P. Et Cederburg et al. montrent que le gain d'une telle
règle disparaît souvent quand on la calibre **uniquement sur le passé** → notre choix 15 (σ_c et standardisation calculés
avec des mois futurs dans les blocs) rend la **référence** elle-même optimiste ; le PPO est comparé à une règle
partiellement clairvoyante. Correction : seuils en fenêtre croissante (expanding), puis re-mesure.

### 5.2 RL au-dessus d'un signal : preuves
- **Benhamou et al. (2020-2021)**, arXiv 2010.09108 (« Bridging the gap between Markowitz planning and deep RL ») et
  arXiv 2104.10483 (ciblage de volatilité par RL avec ou sans modèle) — *(vérifié, résumés)* : en walk-forward, les
  variantes RL sont **difficiles à distinguer entre elles** ; un sur-calque supervisé qui choisit le modèle fait mieux que la
  moyenne naïve. **C, annoncé.**
- **Velay et al. (2023)**, « Benchmarking Robustness of Deep RL approaches to Online Portfolio Management », arXiv
  2306.10950 **[local]** — la plupart des algorithmes ne sont pas robustes, généralisent mal et se dégradent vite en
  backtest *(vérifié)*. **B/C, reproduit au sens « banc d'essai ».**
- **Henderson et al. (2018)**, « Deep Reinforcement Learning that Matters », AAAI *(de mémoire)* ; **Agarwal et al.
  (2021)**, « Deep RL at the Edge of the Statistical Precipice », NeurIPS (prix de l'article remarquable), arXiv 2108.13264
  — *(vérifié)* : avec 3-10 graines, utiliser la moyenne interquartile et des intervalles bootstrap stratifiés ; la médiane
  exige beaucoup de graines. **A (ML), reproduit.**
- Rapport Stanford CS224R (Restrepo) et prépublication Research Square 2026 : en PPO top-K, **la graine domine la variance
  de test plus que tout hyperparamètre** *(vérifié, résumés)*. **C.**
- **Cong et al. AlphaPortfolio** (§3) : l'un des rares cas où le RL construit tout le portefeuille avec Sharpe > 2, mais
  sur l'univers complet (petites capitalisations incluses). **B/D.**
- **DeepTrader (AAAI 2021)**, **HRT (arXiv 2410.14927)**, **Sun et al. CIKM 2024** **[local]** : architectures
  hiérarchiques « sélection de titres + gérant de risque de marché » ; gains annoncés sur indices chinois/américains,
  **non reproduits**. **C/B.**
- **RL hors ligne** (CQL, IQL ; « MetaTrader », AAAI ; arXiv 2505.12759 « Your Offline Policy is Not Trustworthy ») :
  la littérature souligne surtout la **non-fiabilité** des politiques hors ligne sur données financières courtes ;
  aucun chiffre comparatif solide trouvé. **C, annoncé.**
- **FinRL / FinRL-Meta / concours FinRL** **[local : FinRL_DeepSeek]** : cadres ouverts ; les rapports de concours
  montrent une forte variance et peu de comparaisons à des règles simples. **C.**

**Quand le RL bat une règle de volatilité, et quand non (synthèse).** Il ne la bat de façon crédible que si (a) l'action
a beaucoup de degrés de liberté (poids par titre, pas un scalaire), (b) l'horizon a une vraie dynamique (coûts de
rotation, inertie des positions) qui rend γ élevé utile, et (c) il y a des milliers d'épisodes indépendants. Avec **une
décision scalaire mensuelle, γ = 0,3 et < 100 mois**, le problème est un **bandit contextuel** à signal faible : la
littérature de timing (Cederburg ; Asness et al.) prédit exactement notre constat (multiplicateur 0,94-1,09 × règle).
**Recommandation : retirer le PPO de la chaîne de prédiction** (ou le garder comme expérience annexe) et le remplacer
par une règle causale à 1-2 paramètres sur la volatilité de l'excédent actif ; la place naturelle du RL, si l'on y revient,
est la **construction des poids sous coûts** (DEC-59), avec beaucoup plus de données (historique 1982+, univers élargi).

### 5.3 Choix 16 (évaluation par espérance, mise en forme par drawdown)
- **Ng, Harada, Russell (1999)**, « Policy invariance under reward transformations », ICML *(de mémoire)* : seule la mise
  en forme **à potentiel** préserve la politique optimale ; une pénalité additive de drawdown **change l'optimum**. **A.**
- Les pénalités de drawdown/CVaR modifient effectivement le comportement vers l'aversion au risque (arXiv 2311.04946 ;
  MDPI 2026 ; arXiv 2210.08740 : la minimisation de CVaR converge vers l'un de deux optima locaux selon l'initialisation)
  *(vérifié, résumés)*. **C.**
- Politique évaluée ≠ politique apprise : en PPO, la politique stochastique apprise et sa version déterministe (mode ou
  espérance) n'ont pas la même valeur ; la pratique standard est d'évaluer **les deux** et de déclarer laquelle sert.
  **Gain faible** pour la prédiction ; à corriger pour l'honnêteté de la mesure.

---

## 6. Construction de portefeuille relative à l'indice (thème 6 ; choix 5, 6)

- **Part active et erreur de suivi.** Cremers, Petajisto (2009, *RFS*) ; Petajisto (2013, *FAJ*) ; critique
  **Frazzini, Friedman, Pomorski (2016)**, « Deactivating Active Share », *FAJ* 72(2) : 14-21 — la part active trie surtout
  par type d'indice de référence et ne prédit pas la compétence ; utile pour juger les coûts avec l'erreur de suivi
  *(vérifié)*. **A/B, débat reproduit.** Notre part active ≈ 36 % pour une gestion « indicielle améliorée » est
  **typique d'un gérant actif concentré**, pas d'un indiciel amélioré (où l'erreur de suivi visée est de 1-3 %).
- **Coefficient de transfert** (Clarke-de Silva-Thorley 2002, §4) : la construction multiplicative sans plafond ni budget
  donne un TC non contrôlé ; les mégacaps, qui ont des poids élevés, reçoivent des écarts absolus énormes pour une même
  note (e^{m·s} multiplie un grand poids) — d'où les grands paris sur Apple et les mégacaps relevés en 03.
- **Concentration** (GMO, Russell, Vanguard, §2.3) : le biais contre les plus grandes valeurs est le principal facteur de
  sous-performance des gérants actifs en marché concentré ; il s'inverse quand la concentration baisse. **C, concordant.**
- **Gestion indicielle améliorée sous contrainte d'erreur de suivi** : Meade, Valle, Beasley (2025) — pour un réplicat du
  S&P 500, l'erreur de suivi hors échantillon s'améliore avec le nombre de titres ; pour le rendement amélioré, 10-20 titres
  suffisent (*vérifié, résumé*) ; article 2019 (*The Engineering Economist* 64(3)) : bornes basse et haute d'erreur de
  suivi, bat le S&P 500 après coûts sur 10 ans avec erreur de suivi modérée. **B/C.**
- **Méthodologie S&P du flottant** (S&P DJI, « Float Adjustment Methodology ») : IWF = actions disponibles / actions
  totales, détenteurs « stratégiques » au-delà de **5 %** exclus, IWF arrondi en général au point de pourcentage
  *(vérifié via résumé de la version coréenne ; à confirmer sur la version anglaise)*. La consultation « MegaCap » de juin
  2026 **ne change rien au S&P 500** (seuil IWF ≥ 0,10 seulement pour les indices larges) *(vérifié)*.
  https://press.spglobal.com/2026-06-04-S-P-Dow-Jones-Indices-Consultation-on-Treatment-of-MegaCap-Companies-Results
  Aucune méthode publique de reconstruction de l'IWF à partir des 10-K/13F n'a été trouvée. **Implication (choix 5)** :
  l'écart résiduel de 2,6 % aux vrais poids est un pari involontaire ; la cible d'entraînement la plus sûre est le
  **rendement de l'indice réel** (^SP500TR) et, pour l'ancre w_idx, une source de poids réels (positions historiques
  d'un FNB indiciel) — **ce serait un téléchargement : à soumettre à l'utilisateur, rien n'a été téléchargé.**

**Recommandation (piste n° 1, gain fort).** Remplacer w ∝ w_idx·e^{m·s} par une optimisation ou une heuristique
contrôlée : (a) **écart actif additif** w = w_idx + Δ, Δ ∝ α neutralisé (somme nulle par secteur, exposition bêta nulle,
exposition taille nulle — ou au moins bornée), (b) **plafond par titre** sur |Δ| (ex. ±1-2 %) et sur l'écart sectoriel,
(c) **erreur de suivi ex ante cible** (2-3 %/an) avec un modèle de risque simple (facteurs + secteur), (d) bandes de
non-transaction. Mesurer l'effet sur 2013-2020 d'abord ; l'IR baissera probablement en entraînement (on retire la prime
momentum/bêta) mais devrait être **plus stable entre périodes** — c'est précisément ce qui a manqué en 2021-2022.

---

## 7. GNN pour la sélection d'actions (thème 4 ; choix 7)

### 7.1 Ce qui est solide : les effets de voisins (économie)
- **Ali, Hirshleifer (2020)**, « Shared Analyst Coverage: Unifying Momentum Spillover Effects », *JFE* 136(3) : 649-675
  **[local]** — facteur « connected-stock momentum » : alpha 1,68 %/mois (t = 9,67) ; il **subsume** les effets de momentum
  d'industrie, géographique, clients, fournisseurs, segments et technologie *(vérifié)*. **A, reproduit à l'international.**
- **Cohen, Frazzini (2008)** liens économiques ; **Lee, Sun, Wang, Zhang (2019)** liens technologiques ; **Hoberg-Phillips**
  TNIC ; **Parsons, Sabbatucci, Titman (2020)** géographie **[local]**. **A.**
- **« Dual peer effects and cross-stock predictability »** (dépôt de Cambridge) : un indice de pairs économiques n'est
  **pas subsumé** par des modèles ML sur caractéristiques de la firme *(vérifié, extrait)*. **B/C.**
- **Pu, Roberts, Dong, Zohren (2023)**, « Network Momentum across Asset Classes », arXiv 2308.11294 — réseau appris
  (linéaire, interprétable) sur 64 contrats à terme : Sharpe 1,5, 22 %/an après mise à l'échelle de volatilité, 2000-2022
  *(vérifié)*. **C.** Montre qu'un **modèle linéaire de propagation** suffit à capter l'effet réseau.

### 7.2 Ce qui est fragile : les architectures GNN
- **Banc public Qlib (Microsoft)**, moyenne ± écart-type sur 20 graines, marché chinois CSI300 *(vérifié)* :
  - avec **caractéristiques brutes de prix (Alpha360)** : HIST IR 1,37 ± 0,27 ; IGMTF 1,35 ; GATs 1,11 ; LightGBM 0,76 ;
    MLP 0,03 → **le graphe aide quand les caractéristiques sont pauvres** ;
  - avec **158 caractéristiques construites (Alpha158)** : GATs (20 car.) IR 0,73 ± 0,19 < Linéaire 0,92 < LightGBM 1,02 <
    MLP 1,14 ± 0,23 < DoubleEnsemble 1,34 → **avec des caractéristiques riches, le GNN ne bat ni le linéaire ni les arbres**.
  **B, reproduit (multi-graines, code public).** C'est exactement notre situation (398 caractéristiques) : G (GNN) fait
  moins bien que L en entraînement (IR 0,91 vs 1,21), et l'écart de validation en faveur de G (0,44 vs 0,20) est dans la
  marge d'erreur (≈ 0,5 d'erreur type sur 2 ans).
- **HATS** (Kim et al. 2019, arXiv 1908.07999) : les auteurs notent eux-mêmes que des relations fixes ne sont utiles
  que dans certaines conditions de marché *(vérifié)*. **C.**
- **RSR** (Feng et al. 2019, *ACM TOIS*, arXiv 1809.09441) : rendements annoncés 98 % (NYSE) et 71 % (NASDAQ) sur les
  données de test 2017 ; **aucune réplication indépendante trouvée** ; ces niveaux sont invraisemblables pour une stratégie
  investissable. **C, annoncé seulement.**
- **STHAN-SR** (Sawhney et al., AAAI 2021, hypergraphe + attention de Hawkes) ; **FinGAT** (Hsu et al., *IEEE TKDE*
  2021, *de mémoire*) ; **THGNN** (Xiang et al., CIKM 2022, *de mémoire*) ; **MASTER** (Li et al., AAAI 2024, 38(1) :
  162-170, porte « marché » + attention intra/inter-titres) — tous annoncent des gains sur CSI300/CSI800/NASDAQ/NYSE,
  quotidiens, sans coûts ni comparaison à un modèle à arbres bien réglé. **B/C, annoncé.**
- **Revue GNN finance** (Wang et al., arXiv 2111.15367) **[local]** et revue systématique Olorunnimbe-Viktor (2023,
  *Artificial Intelligence Review*) : reproductibilité rarement assurée *(vérifié)*.
- **Graphes signés** : SGCN (Derr, Ma, Tang 2018, arXiv 1808.06354) ; aucune application financière solide trouvée ; les
  comparaisons génériques montrent que supprimer les arêtes négatives (notre choix) est l'option de base la plus faible.
  **C.**
- **Architectures hétérogènes générales** : R-GCN avec **décomposition en bases partagées** (Schlichtkrull et al. 2018,
  ESWC) et HGT (Hu et al. 2020, WWW) *(de mémoire)* — réduisent fortement les paramètres par relation. **A (ML).**

**Implication (gain moyen à faible).** (1) Le test décisif demandé au choix 7 n'est pas fait dans la littérature pour le
S&P 500 mensuel ; la preuve indirecte (Qlib, Ali-Hirshleifer) dit que **l'apport du graphe passe surtout par « le
rendement moyen des voisins, par type de lien »**, ajoutable comme 12-22 colonnes au modèle linéaire L. (2) Si l'on garde
un GNN : R-GCN à bases partagées (3-4 bases au lieu de 22 canaux × 32), attention par relation, arêtes signées gardées
(poids dans [−1, 1]), et **ablation par graphe aléatoire de même degré** pour prouver que la structure compte.

---

## 8. Protocole : Sharpe dégonflé, PBO/CSCV, purge, graines, tests multiples (thème 7 ; choix 3, 11, 15)

- **Bailey, López de Prado (2014)**, « The Deflated Sharpe Ratio », *JPM* **[local]** ; **Bailey, Borwein, López de
  Prado, Zhu (2017)**, « The Probability of Backtest Overfitting », *J. Computational Finance* **[local]**. **A, reproduit.**
- **Arian, Norouzi Mobarekeh, Seco (2024)**, « Backtest overfitting in the machine learning era: A comparison of
  out-of-sample testing methods in a synthetic controlled environment », *Knowledge-Based Systems*, doi
  10.1016/j.knosys.2024.112477 — *(vérifié, abrégé)* : **CPCV** a le PBO le plus bas et la statistique DSR la plus haute ;
  le **walk-forward** prévient mal les fausses découvertes ; données S&P 500 synthétiques/historiques. **B.**
- **Harvey, Liu, Zhu (2016)**, « …and the Cross-Section of Expected Returns », *RFS* 29(1) : 5-68 — seuil t > 3,0 après
  tests multiples *(vérifié)* ; Harvey & Liu (2015, *JPM*, « Backtesting ») : décote du Sharpe selon le nombre d'essais
  *(de mémoire)*. **A, reproduit.**
- **López de Prado (2018)**, *Advances in Financial ML*, ch. 7 **[local]** : purge des étiquettes qui chevauchent la
  période de test + **embargo** après chaque bloc test (ordre de grandeur ≈ 1 % des observations) *(de mémoire)*.
- **Agarwal et al. 2021** (§5.2) pour le nombre de graines et l'agrégation.

**Calcul des mois nécessaires (choix 3).** Pour détecter, à t = 2, un gain d'IR Δ entre deux variantes **dont l'écart de
rendement a lui-même un IR Δ**, il faut T ≈ (2/Δ)² années : Δ = 0,5 → 16 ans ; Δ = 0,3 → 44 ans ; Δ = 0,1 → 400 ans.
Les variantes PPO (écarts de 0,01-0,1 d'IR) sont donc **indiscernables** sur 85 mois, quel que soit le bootstrap. Avec
≥ 21 variantes testées, le Sharpe dégonflé exige en plus un relèvement du seuil. Recommandation : (1) tenir un
**compteur d'essais** dans `plan/11` et calculer DSR et PBO (CSCV, 16 blocs) sur la matrice variantes × mois déjà
disponible ; (2) n'accepter une variante que si le gain est ≥ 0,3 d'IR **et** PBO < 0,2 ; (3) calibrer toute règle
de référence en fenêtre croissante (choix 15) ; (4) embargo d'un mois entre fenêtre d'entraînement et décision
(choix 11 ; coût : un mois de données, gain : suppression de la fuite d'une nuit). **Gain moyen indirect.**

---

## 9. Données longues, augmentation, synthétique, transfert de régimes (thème 8)

- **Gu-Kelly-Xiu (2020)** : 30 000 titres, 1957-2016, 94 caractéristiques × 8 macro ; validation 12 ans, test 30 ans
  (fenêtre croissante). Le volume de données est une condition du succès des réseaux. **A, reproduit.**
- **Choi, Jiang, Zhang**, « Alpha Go Everywhere: Machine Learning and International Stock Returns » (ABFER 2023 ;
  publication en revue à vérifier) — *(vérifié, résumé)* : les réseaux entraînés **marché par marché** font mieux qu'un
  modèle global entraîné sur les données américaines ; les arbres souffrent quand les données sont rares. **B.**
- **Capponi et al. (2025)**, « The Nonstationarity-Complexity Tradeoff in Return Prediction », arXiv 2512.23596 / SSRN
  5980654 — choix conjoint de la classe de modèle et de la **longueur de fenêtre** : R² OOS +14 à +23 % vs fenêtres
  glissantes standard (17 portefeuilles d'industries) *(vérifié, abrégé)*. **C.**
- **Wong (2020)**, arXiv 2003.02515 : réseau non stationnaire, corrélation de rang 4,69 %, ≈ 2× la fenêtre croissante
  dans le cadre GKX *(vérifié, résumé)*. **C.**
- **Ziyin et al. (2021)**, « Theoretically Motivated Data Augmentation and Regularization for Portfolio Construction »,
  arXiv 2106.04114 — l'injection de bruit dans les rendements observés découle de la théorie *(vérifié, résumé)*. **C.**
- Augmentation par « titres synthétiques » combinaisons linéaires de titres réels (2022, référence arXiv exacte non confirmée) et par
  diffusion (arXiv 2402.06656 : +7,2 % et +27,8 % de rendement relatif sur deux jeux) *(vérifié, résumés)*. **C.**
- **Kuo et al. (2021)** marché génératif adverse pour RL ; **Carr-López de Prado** backtests synthétiques **[local]**.

**Implication (gain fort à moyen pour la piste n° 3).** Notre fenêtre de 36-60 mois sur ~500 titres est **10 à 50 fois
plus petite** que celle des articles qui réussissent avec des réseaux. Deux leviers, dans l'ordre : (1) **élargir
l'univers d'entraînement** aux ~1 000-1 500 plus grandes capitalisations américaines (même distribution de titres
« investissables », beaucoup plus d'exemples), tout en appliquant le modèle au seul S&P 500 ; (2) **allonger l'historique**
(la « deuxième boucle 1982-2023 » du plan), en fenêtre croissante ou longue (≥ 120 mois) avec pondération décroissante
des mois anciens. L'augmentation synthétique vient bien après (preuve C). Les deux leviers 1 et 2 supposent des données
nouvelles : **à planifier avec le planificateur de téléchargements et l'accord de l'utilisateur.**

---

## 10. Modèles de fondation, transformateurs, LLM (thème 9) — avec scepticisme

- **Rahimikia, Ni, Wang (2025-2026)**, « Re(Visiting) Time Series Foundation Models in Finance », arXiv 2511.18578 —
  *(vérifié)* : les modèles de fondation de séries temporelles **ne battent pas de façon constante** des références fortes ;
  hors de la boîte (zéro-coup) ils sont **généralement mauvais** ; seul le pré-entraînement **natif finance** améliore la
  performance brute sur fenêtres longues. **C, mais conclusion négative crédible.**
- **Kronos** (arXiv 2508.02739) **[local]** : modèle de fondation pour chandeliers, gains annoncés. **C.**
- **Banc Qlib** : le Transformer « simple » est parmi les plus faibles sur Alpha158 (IR 0,40 ± 0,26) *(vérifié)*. **B.**
- **AIPM** (Kelly et al. 2025, §3) : l'attention **entre titres** dans le SDF est la version sérieuse de l'idée. **B.**
- **Chen, Kelly, Xiu**, « Expected Returns and Large Language Models » (SSRN/AFA ; présenté 2022-2024) : représentations
  LLM des dépêches > modèles de mots pour prévoir les rendements ; réaction lente aux nouvelles *(vérifié, résumés ; pas
  de chiffre de Sharpe confirmé)*. **B, annoncé.**
- **Lopez-Lira, Tang**, « Can ChatGPT Forecast Stock Price Movements? », arXiv 2304.07619 (v6, oct. 2025) : prévisibilité
  au jour le jour, concentrée dans les **petites** valeurs et les mauvaises nouvelles ; **les rendements de la stratégie
  baissent à mesure que l'usage des LLM se répand** *(vérifié)*. **B.**
- Fuite temporelle : **Glasserman, Lin (2023)** arXiv 2309.17322 ; **Look-Ahead-Bench** (2601.13770) ; **Profit Mirage**
  (2510.07920) ; **FINSABER** (2505.07078) — les stratégies LLM perdent leur avantage sur périodes longues et univers
  larges **[local]** ; « Does Training on Future Data Pay? » arXiv 2609.20554 *(vérifié, titre)*. **B/C, critiques
  reproduites.**

**Implication (gain faible).** Rien n'indique qu'un modèle de fondation ou un LLM améliore la prévision **mensuelle en
coupe des grandes capitalisations** au-delà d'un bon modèle sur caractéristiques ; toute période antérieure à la date de
coupure d'un LLM est contaminée. À n'envisager qu'en lecture de textes datés (déjà le rôle de Fino1) et pour fabriquer des
liens, pas comme prédicteur.

---

## 11. Réponse aux 16 choix fragiles du §6 de 02 (une ligne de verdict chacun)

| # | choix | ce que dit la littérature | action proposée | gain prédiction | preuve |
|---|---|---|---|---|---|
| 1 | Perte = IR sur la fenêtre | objectif scalaire très bruité (ET ≈ 0,5 sur 5 ans) ; les pertes Sharpe marchent avec beaucoup de pas de temps ou un rétrécissement fort ; les réseaux de portefeuille ne battent pas la variance minimale sous CSCV (Maggiolo-Szehr) ; l'aversion au risque régularise (Simon et al.) ; KNS | perte par titre-mois (MSE/rang du rendement résiduel) + construction séparée ; ou utilité moyenne-variance active avec coûts + ridge KNS ; témoin Brandt-Santa-Clara-Valkanov linéaire | **fort** | A/B |
| 2 | z-score par graine puis moyenne | moyenne simple des prévisions brutes ; α = IC·σ·z ; TE cible | moyenne des notes brutes, recalibrage unique de l'échelle sur l'erreur de suivi visée | **moyen** | B |
| 3 | Blocs du PPO v2 avec années futures | walk-forward ancré ou CPCV + purge/embargo ; PBO, DSR ; Δ IR 0,1 indétectable sur 85 mois | CPCV sur la matrice existante, compteur d'essais, seuil Δ ≥ 0,3 | moyen indirect | A/B |
| 4 | Gérant scalaire RL, γ = 0,3 | bandit contextuel à signal faible ; les surcouches de volatilité ne battent pas le non-géré en temps réel (Cederburg) ; la gestion par la vol. propre d'une stratégie long-court marche (Barroso-Santa-Clara) | retirer le PPO ; règle causale sur la vol. de l'excédent actif | moyen (moins de variance) | A |
| 5 | Réplicat maison du flottant | IWF S&P : seuil 5 %, arrondi ; pas de méthode publique de reconstruction | entraîner contre ^SP500TR ; poids réels via positions de FNB (téléchargement à autoriser) | moyen | B |
| 6 | Portefeuille multiplicatif sans plafond | TC non contrôlé ; mégacaps surexposées ; biais anti-mégacaps coûteux en marché concentré | écart actif additif neutre bêta/taille/secteur, plafonds, TE cible | **fort** | A/B |
| 7 | Graphe agrégé par moyennes | avec caractéristiques riches, GNN ≤ linéaire/arbres (Qlib) ; effets de voisins captés par un facteur simple (Ali-Hirshleifer) | colonnes « rendement des voisins par lien » dans L ; sinon R-GCN à bases, arêtes signées, ablation graphe aléatoire | moyen à faible | A/B |
| 8 | NaN → rang médian | imputation médiane biaisée (Freyberger et al. 2025, *RFS* 38(3) : 760-802) ; manque non aléatoire (Bryzgalova et al. 2025, *RFS* 38(3) : 803-882 : > 70 % des firmes concernées) ; mais une étude (arXiv 2207.13071) trouve la moyenne en coupe presque aussi bonne pour la prédiction | indicateur de manque **par colonne** (ou par famille élargie) + imputation conditionnelle simple ; réduction de dimension (IPCA/ridge) | faible à moyen | A |
| 9 | Pas de contexte macro dans le scoreur | GKX : interactions caractéristiques × 8 macro ; Chen-Pelger-Zhu : états macro par LSTM ; MASTER : porte « marché » | 3-8 variables macro en interaction (produit) dans L, ou porte de rééchelonnement des caractéristiques | inconnu à moyen | A/B |
| 10 | Univers et rendements de radiation | Shumway (1997, *JF* 52(1) : 327-340) : rendements de radiation omis, grands et négatifs ; Shumway-Warther (1999) : −55 % pour le Nasdaq *(vérifié)* ; −30 % NYSE/AMEX *(de mémoire)* | imputer −30 % aux radiations pour performance ; rares dans le S&P 500 (sortie d'indice avant radiation) | faible | A |
| 11 | Pas d'embargo (fuite d'une nuit) | purge + embargo (López de Prado) | trou d'un mois | faible | A |
| 12 | Coûts 2-10 pb, sans impact | impact moyen ≈ 9 pb grandes capitalisations, 15 pb pondéré en dollars (Frazzini-Israel-Moskowitz 2018, SSRN 3229719) *(vérifié)* ; coûts dans la perte (Jensen et al.) ; Novy-Marx-Velikov 2016 *RFS* *(de mémoire)* | ≥ 10 pb par aller simple + pénalité de rotation avec dérive dans la perte | moyen (net) | A |
| 13 | Datation OSAP | OSAP : « signal yyyymm tradable à la fin du mois yyyymm », prédit les rendements à partir de la fin du mois *(vérifié, FAQ openassetpricing.com)* ; décalage comptable de 6 mois ; correctifs de biais de prévision (AnnouncementReturn, oct. 2024) ; déclin après publication (McLean-Pontiff) | vérifier que t.loc[m] est connu à la date de décision ; n'utiliser un signal qu'après sa date de publication académique (ou au moins tester la variante) ; utiliser la version OSAP ≥ oct. 2024 | faible à moyen | A |
| 14 | SIC actuel en repli | Kahle-Walkling (1996, *JFQA*) : désaccords importants entre classifications CRSP et Compustat *(de mémoire)* | SIC historique (EDGAR) quand disponible | faible | A |
| 15 | Règle et normalisation sur mois futurs | les règles de timing calibrées sur tout l'échantillon surestiment le gain (Cederburg) | fenêtre croissante pour la règle de référence | faible pour la prédiction, **fort pour la justesse de la comparaison** | A |
| 16 | Espérance du mélange ≠ politique tirée ; drawdown non déclaré | seule la mise en forme à potentiel préserve l'optimum (Ng et al. 1999) | évaluer et déclarer la même politique ; ranger le drawdown dans la famille de shaping | faible | A |

---

## 12. Autres pistes pertinentes (thème 10)

- **Arbres et ensembles hétérogènes** : sur Alpha158 (caractéristiques riches), LightGBM et DoubleEnsemble battent les
  réseaux et les GNN (Qlib, §7.2). Un **LightGBM/XGBoost walk-forward** sur nos 398 colonnes est le témoin manquant le
  moins cher. **Gain moyen, preuve B reproduite.**
- **AP-Trees** : Bryzgalova, Pelger, Zhu (2025), « Forest Through the Trees », *JF* 80(5) : 2447-2506 — portefeuilles
  long seulement, peu nombreux, pondérés par la capitalisation, Sharpe OOS jusqu'à ×3 vs tris et portefeuilles ML
  *(vérifié)*. Utile comme **base de facteurs** pour neutraliser ou évaluer. **A.**
- **Dispersion en coupe** : De Silva, Sapra, Thorley (2001, *FAJ* 57(5)) — l'opportunité active augmente avec la
  dispersion, l'IR reste ~constant *(vérifié)*. Variable candidate pour la règle d'intensité (mieux que la vol. du
  marché). **B.**
- **Résumé de référence** : Kelly, Xiu (2023), « Financial Machine Learning », *Foundations and Trends in Finance* 13(3-4) :
  205-363, NBER w31502 *(vérifié)* — à lire en entier avant toute nouvelle architecture.
- **Gain marginal attendu du travail sur 2013-2020** : comme l'entraînement est « gelé », les mesures ci-dessus doivent
  être testées sur les mois d'entraînement avec un protocole qui compte les essais (§8) ; **une seule** relecture de 2021-2022
  à la fin, conformément aux règles.

---

## 13. Ce qui est reproduit et ce qui n'est qu'annoncé (récapitulatif)

**Reproduit ou robuste (A, plusieurs équipes ou banc multi-graines)** : GKX 2020 ; Jensen-Kelly-Pedersen 2023 ;
McLean-Pontiff 2016 ; Harvey-Liu-Zhu 2016 ; Cederburg et al. 2020 (réplication négative de Moreira-Muir) ;
Barroso-Santa-Clara 2015 ; Kozak-Nagel-Santosh 2020 ; Clarke-de Silva-Thorley 2002/2005 ; énigme de combinaison ;
Ali-Hirshleifer 2020 ; banc Qlib (20 graines) ; Frazzini-Israel-Moskowitz (données réelles) ; Shumway 1997 ;
Bailey-López de Prado (DSR, PBO) ; Agarwal et al. 2021.

**Annoncé seulement (une équipe, souvent sans coûts ni grande capitalisation)** : RSR, HATS, STHAN-SR, FinGAT, THGNN,
MASTER, HIST ; AlphaPortfolio ; Chen-Pelger-Zhu (chiffres variables selon version) ; AIPM ; Lim-Zohren-Roberts ;
Poh et al. ; Network Momentum ; les RL hiérarchiques et hors ligne ; les modèles de fondation ; les augmentations
synthétiques ; Capponi et al. ; Benhamou et al.

---

## 14. Sources (liens consultés ou cités)

1. Avramov, Cheng, Metzker 2023, MS — https://doi.org/10.1287/mnsc.2022.4449
2. Li, Rossi, Yan, Zheng 2025, JFE — https://ideas.repec.org/a/eee/jfinec/v172y2025ics0304405x25001461.html
3. Gu, Kelly, Xiu 2020, RFS — https://www.nber.org/papers/w25398 [local]
4. Kelly, Malamud, Zhou 2024, JF — https://econpapers.repec.org/RePEc:bla:jfinan:v:79:y:2024:i:1:p:459-503
5. Kelly, Kuznetsov, Malamud, Xu 2025, AIPM — https://www.nber.org/papers/w33351 [local]
6. Didisheim, Ke, Kelly, Malamud, APT or AIPT — https://nber.org/papers/w33012
7. Jensen, Kelly, Pedersen 2023, JF — https://nber.org/system/files/working_papers/w28432/w28432.pdf [local]
8. McLean, Pontiff 2016, JF — https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32
9. Timmermann et al., « Overhyped? » — https://hkubs.hku.hk/event/overhyped-can-machine-learning-models-reliably-predict-stock-returns
10. Quantile NN around the globe — https://arxiv.org/abs/2408.07497
11. Cakici, Fieberg, Metko, Zaremba, Review of Finance 2024 — https://econpapers.repec.org/RePEc:oup:revfin:v:28:y:2024:i:1:p:1-44.
12. Leippold, Wang, Zhou 2022, JFE — https://econpapers.repec.org/RePEc:eee:jfinec:v:145:y:2022:i:2:p:64-82
13. S&P Global Market Intelligence, momentum/valeur 2021 — https://www.spglobal.com/market-intelligence/en/news-insights/research/leadership-change-that-matters-a-value-and-momentum-story
14. Man Group 2022 — https://www.man.com/insights/views-from-the-floor-2022-august-16
15. FTSE Russell, Factor recap 2022 — https://www.lseg.com/en/insights/ftse-russell/factor-recap-2022-providing-ballast-whipsawing-markets
16. CFA Institute 2023 — https://blogs.cfainstitute.org/investor/2023/03/31/will-factor-performances-comeback-persist/
17. Russell Investments 2024, concentration — https://russellinvestments.com/us/blog/market-concentration-active-management
18. Vanguard, concentration — https://corporate.vanguard.com/content/corporatesite/us/en/corp/articles/less-concentrated-markets-could-buoy-active-managers.html
19. GMO, Magnificently Concentrated — https://www.gmo.com/americas/research-library/magnificently-concentrated_gmoquarterlyletter/
20. Zhang, Zohren, Roberts, end-to-end — https://arxiv.org/abs/2111.09170
21. Lim, Zohren, Roberts 2019 — https://arxiv.org/abs/1904.04912
22. Maggiolo, Szehr, J. Risk Model Validation — https://ideas.repec.org/a/rsk/journ5/7957638.html
23. End-to-end parametric policies, futures timing — https://arxiv.org/pdf/2607.00475
24. Simon, Weibels, Zimmermann, MS 2026 — https://pubsonline.informs.org/doi/10.1287/mnsc.2025.00721
25. Kozak, Nagel, Santosh 2020, JFE — https://www.nber.org/papers/w24070
26. Chen, Pelger, Zhu 2024, MS — https://arxiv.org/abs/1904.00745
27. Guijarro-Ordonez, Pelger, Zanotti, MS — https://arxiv.org/abs/2106.04028
28. Cong, Tang, Wang (Zhang), AlphaPortfolio — https://ideas.repec.org/p/nbr/nberwo/35195.html
29. Jensen, Kelly, Malamud, Pedersen, implementable frontier — https://papers.ssrn.com/abstract=4187217
30. Poh, Lim, Zohren, Roberts, learning to rank — https://arxiv.org/abs/2012.07149
31. MSCI Barra, Converting scores into alphas — https://www.msci.com/documents/10199/1645561/PI_Converting_Scores_Into_Alphas.pdf
32. Clarke, de Silva, Thorley 2002, FAJ — https://ideas.repec.org/a/taf/ufajxx/v58y2002i5p48-66.html
33. Clarke, de Silva, Thorley 2005, FAJ — https://ideas.repec.org/a/taf/ufajxx/v61y2005i5p70-83.html
34. Rapach, Strauss, Zhou 2010, RFS — https://ideas.repec.org/a/oup/rfinst/v23y2010i2p821-862.html
35. Forecast combination puzzle — https://arxiv.org/abs/1505.00475
36. Banc Qlib — https://github.com/microsoft/qlib/blob/main/examples/benchmarks/README.md
37. Cederburg, O'Doherty, Wang, Yan 2020, JFE — https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117
38. DeMiguel, Martín-Utrera, Uppal 2024, JF — https://ideas.repec.org/a/bla/jfinan/v79y2024i6p3859-3891.html
39. Barroso, Santa-Clara 2015, JFE — https://econpapers.repec.org/RePEc:eee:jfinec:v:116:y:2015:i:1:p:111-120
40. Wang, Yan 2021, downside vol — https://www.lehigh.edu/~xuy219/research/Downside.pdf
41. Harvey et al. 2018, JPM — https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf
42. Asness et al. 2017, contrarian factor timing — https://www.aqr.com/Insights/Research/Journal-Article/Contrarian-Factor-Timing-is-Deceptively-Difficult
43. Benhamou et al., Markowitz vs DRL — https://arxiv.org/abs/2010.09108
44. Benhamou et al., vol targeting RL — https://arxiv.org/abs/2104.10483
45. Velay et al., robustness DRL — https://arxiv.org/abs/2306.10950 [local]
46. Sood et al., DRL vs MVO — https://arxiv.org/abs/2602.17098
47. Agarwal et al. 2021, NeurIPS — https://arxiv.org/abs/2108.13264
48. Restrepo, CS224R (graines PPO) — https://cs224r.stanford.edu/projects/pdfs/Andres%20Felipe%20Restrepo%20submission_416172045/CS224R_Project_Final_Report__1_.pdf
49. Offline policy not trustworthy — https://arxiv.org/abs/2505.12759
50. Long-run CVaR MDP — https://arxiv.org/abs/2210.08740
51. Contraintes et non-stationnarité RL — https://arxiv.org/abs/2311.04946
52. Frazzini, Friedman, Pomorski 2016, FAJ — https://ideas.repec.org/a/taf/ufajxx/v72y2016i2p14-21.html
53. Gestion indicielle améliorée, Eng. Economist 2019 — https://econpapers.repec.org/RePEc:taf:uteexx:v:64:y:2019:i:3:p:227-253
54. Revue index tracking 2026 — https://arxiv.org/abs/2601.03927
55. S&P DJI, Float Adjustment Methodology — https://www.spglobal.com/spdji/en/documents/methodologies/methodology-float-adjustment.pdf
56. S&P DJI, consultation MegaCap 2026 — https://press.spglobal.com/2026-06-04-S-P-Dow-Jones-Indices-Consultation-on-Treatment-of-MegaCap-Companies-Results
57. Ali, Hirshleifer 2020, JFE — https://www.nber.org/papers/w25201 [local]
58. Dual peer effects — https://www.repository.cam.ac.uk/items/c9345bde-eace-4e97-b666-094549a2bda0
59. Pu, Roberts, Dong, Zohren, network momentum — https://arxiv.org/abs/2308.11294
60. HATS — https://arxiv.org/abs/1908.07999
61. RSR, Feng et al. — https://arxiv.org/abs/1809.09441
62. STHAN-SR, AAAI 2021 — https://ojs.aaai.org/index.php/AAAI/article/view/16127
63. MASTER, AAAI 2024 — https://ojs.aaai.org/index.php/AAAI/article/view/27767
64. HIST — https://arxiv.org/abs/2110.13716
65. SGCN — https://arxiv.org/abs/1808.06354
66. Olorunnimbe, Viktor 2023 — https://link.springer.com/article/10.1007/s10462-022-10226-0
67. Arian et al. 2024, KBS (CPCV) — doi 10.1016/j.knosys.2024.112477
68. Harvey, Liu, Zhu 2016, RFS — https://nber.org/papers/w20592
69. Freyberger, Höppner, Neuhierl, Weber 2025, RFS — https://ideas.repec.org/a/oup/rfinst/v38y2025i3p760-802..html
70. Bryzgalova, Lerner, Lettau, Pelger 2025, RFS — https://ideas.repec.org/a/oup/rfinst/v38y2025i3p803-882..html
71. Imputation comparée — https://arxiv.org/abs/2207.13071
72. Chen, Zimmermann, Open Source AP — https://www.federalreserve.gov/econres/feds/open-source-cross-sectional-asset-pricing.htm
73. FAQ OSAP (datation) — https://www.openassetpricing.com/faq/
74. Shumway 1997, JF — https://ideas.repec.org/a/bla/jfinan/v52y1997i1p327-40.html
75. Shumway, Warther 1999, JF — https://ideas.repec.org/a/bla/jfinan/v54y1999i6p2361-2379.html
76. Frazzini, Israel, Moskowitz, Trading Costs — https://papers.ssrn.com/abstract=3229719
77. Gu, Kelly, Xiu 2021, autoencodeur — https://econpapers.repec.org/RePEc:eee:econom:v:222:y:2021:i:1:p:429-450
78. Choi, Jiang, Zhang, Alpha Go Everywhere — https://www.abfer.org/media/abfer-events-2023/annual-conference/papers-investment/AC23P3084-Alpha-Go-Everywhere-Machine-Learning-and-International-Stock-Returns.pdf
79. Capponi et al., nonstationarity-complexity — https://arxiv.org/abs/2512.23596
80. Wong 2020 — https://arxiv.org/abs/2003.02515
81. Ziyin et al. 2021 — https://arxiv.org/abs/2106.04114
82. Diffusion pour facteurs — https://arxiv.org/abs/2402.06656
83. Rahimikia, Ni, Wang, TSFM en finance — https://arxiv.org/abs/2511.18578
84. Lopez-Lira, Tang — https://arxiv.org/abs/2304.07619
85. Chen, Kelly, Xiu, LLM et rendements — https://jacobslevycenter.wharton.upenn.edu/wp-content/uploads/2024/09/Kelly-WhartonJL.pdf
86. Training on future data — https://arxiv.org/abs/2609.20554
87. Bryzgalova, Pelger, Zhu 2025, JF — https://ideas.repec.org/a/bla/jfinan/v80y2025i5p2447-2506.html
88. De Silva, Sapra, Thorley 2001, FAJ — https://ideas.repec.org/a/taf/ufajxx/v57y2001i5p29-42.html
89. Kelly, Xiu 2023, Financial Machine Learning — https://nowpublishers.com/article/Details/FIN-064
90. Shu, Yu, Mulvey, jump models — https://arxiv.org/abs/2402.05272

Références de mémoire (non relues ici, à vérifier avant citation) : Brandt-Santa-Clara-Valkanov 2009 (RFS) ;
Moreira-Muir 2017 (JF) ; Daniel-Moskowitz 2016 (JFE) ; Barroso-Detzel 2021 (JFE) ; Haddad-Kozak-Santosh 2020 (RFS) ;
Lo 2002 (FAJ) ; Henderson et al. 2018 (AAAI) ; Ng-Harada-Russell 1999 (ICML) ; Schlichtkrull et al. 2018 (R-GCN) ;
Hu et al. 2020 (HGT) ; Kahle-Walkling 1996 (JFQA) ; Novy-Marx-Velikov 2016 (RFS) ; Grinold 1994 (JPM) ;
Cremers-Petajisto 2009 (RFS) ; FinGAT (TKDE 2021) ; THGNN (CIKM 2022).
