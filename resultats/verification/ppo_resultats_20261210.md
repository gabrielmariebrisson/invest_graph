# PPO réduit — résultats du 10/12/2026 (blocs exclus, 3 scoreurs, 10 graines par cas)

Cadre : S&P 500, décisions mensuelles. Le scoreur (supervisé, notes figées, IR ≈ 1,0-1,2 sur 2013-2020) choisit les
titres ; le PPO ne décide que m (amplitude des paris : w ∝ w_indice·exp(m·note)) et c (liquidités), selon le contexte
macro (p.ctx, ~49 colonnes) + liquidités + désaccord entre graines. Code : ig/ppo_reduit.py, scripts/entrainer_ppo_reduit.py
(chaînes de 12 mois, GAE, PPO clip 0,2, 300 itérations, 16 départs × 4 « frères » par itération, récompense =
log-excédent net vs S&P, piste S1 = moins la moyenne des frères). Exécuteur réaliste (spread, ordre minimal).
Protocole : 2 blocs (2013-2016, 2017-2020) ; pour chaque bloc, PPO entraîné SANS le bloc ± 12 mois de purge, puis
évalué dessus. Données d'apprentissage très courtes : ~30 mois (2013-06 → 2015-12) pour évaluer 2017-2020, ~24-36 mois
(2018-2020) pour 2013-2016. Critère : battre la RÈGLE FIXE de volatilité (m = min(1, σ_cible/σ_réalisée), σ_cible =
médiane de l'apprentissage) ET le scoreur seul (m = 1), en IR, sur les deux blocs, pour la majorité des graines.

Résultats (graines qui battent les deux références / 10) — la règle fixe bat le scoreur seul dans 6 cas sur 6 :
| variante | 2013-2016 | 2017-2020 | comportement appris |
|---|---|---|---|
| base (m ∈ [0,2], c ≤ 100 %) | 0-9/10 selon le scoreur | 0/10 partout (IR −0,6 à 0,1) | 2017-20 : m ≈ 0,5, jusqu'à 26 % de liquidités |
| obs_reduite (vol, VIX, dispersion) | 0-4/10 | 0/10 | m ≈ 1,4-1,8 |
| sans_liq (m ∈ [0,5 ; 1,5]) | 0-5/10 | 0/10 | m ≈ 0,7 en 2017-20 |
| residuel (règle fixe × (1 ± 0,3)) | 0-3/10 | 0/10 | le plus proche de la règle, jamais au-dessus |
| libre (m ∈ [−1,4], dim 64) | 0/10 | 0/10 (IR −0,4 à −0,5) | 2013-16 (appris sur 2018-20) : m ≈ 2,5-3,3 ; 2017-20 (appris sur 2013-15) : m ≈ −0,24 (contre le scoreur) |
| libre_long (24 mois, 600 itér.) | en cours | en cours | |
Diagnostic : sur-apprentissage du régime de la période d'apprentissage (agressif après une hausse, défensif / contrarian
après une période agitée) ; très peu de mois et 2-3 épisodes de crise ; plus de liberté = pire.

## Recherche du 10/12 (soir) — à lire par l'architecte
### Internet (rapport complet résumé)
Défauts relevés dans ig/ppo_reduit.py : observations NON normalisées (~49 colonnes de ctx brutes dans un tanh → saturation,
réaction au NIVEAU du régime) ; aucune régularisation (pas d'entropie, pas de L2, lr constant, log_std peut s'effondrer) ;
tronc à l'initialisation PyTorch par défaut. Références : Andrychowicz et al. 2021 (normaliser les observations, dernière
couche ×0,01, std initiale ≈ 0,5, tanh, valeur séparée, clip 0,25) ; Huang et al. 2022 (37 détails : orthogonale, lr
linéaire décroissant, clip de valeur, KL) ; Cobbe et al. 2019 (L2 1e-4, dropout 0,1) ; batch norm DÉCONSEILLÉ en RL sur
petits lots ; TD3+BC (Fujimoto & Gu 2021 : terme quadratique vers l'action de référence) ; RL résiduel (Silver 2018) ;
CSCV / Sharpe dégonflé (López de Prado) ; cyber : taux de base (Axelsson 2000), CUSUM / BOCPD (Adams & MacKay 2007), agents
CAGE qui sur-apprennent leur simulateur (Wolk 2022), randomisation de domaine, RL adversarial (Pinto 2017). Cederburg et al.
2020 : la gestion par la volatilité elle-même est fragile hors échantillon (marge mince). Aucun papier ne montre un RL
mensuel < 100 mois battant une règle de volatilité.
Variantes proposées : 1 ancre_regle (résiduel + β·(m − m_règle)² + z-score fixe + L2 vers l'init), 2 alerte_cusum (pas de
RL : règle + alerte CUSUM), 3 norm_details (z-score, orthogonale/0,01, lr décroissant, entropie 1e-3, époques 2, L2),
4 bootstrap_alea (chaînes par bootstrap stationnaire + volatilité perturbée), 5 ensemble_vote (médiane de 10 graines,
retour à la règle si désaccord), 6 marche_long (exposition apprise sur le marché depuis 1926 — téléchargement à autoriser).
### État de l'art local (etat_art/NOTES_DE_LECTURE.md = NL, plan/07)
Velay NL:82-87 (mémorisation, IR_test/IR_val ≈ 0,6) ; Dirichlet NL:89-97 + 07:260-265 (sans signal stable → retour à
l'indice ; registre des essais, DSR, ≥ 10 graines) ; DeepTrader NL:364-369 (récompense −MDD : MDD 22,6 % contre > 45 %) ;
HRT NL:72-80 (pénalités rotation/drawdown) ; Palmer cyber NL:542-550 (permutation / bruit par épisode contre la
mémorisation, adversaire, EWC) ; données longues : DJIA 1971-1999, CRSP 1926, AIPM 1963-2022, synthétique TimeGAN.
Pistes : (1) (m, c) appris sur l'indice long, scoreur gelé ; (2) permutation + bruit macro + bootstrap par blocs ;
(3) décision discrète à 3 niveaux {défensif, règle, agressif} + pénalité d'écart à la règle ; (4) récompense −drawdown +
≥ 10 graines ; (5) comparateur SAC, IR Quotient, DSR.

## Recherche « architectures » (10/12, nuit) — internet (cyber) + état de l'art local
Internet : hiérarchie de spécialistes en cyber — CAGE-4 (Singh et al., arXiv 2410.17351) : chef par RÈGLE −129,5 contre
−179,8 pour le MARL plat (≈ −28 % de pénalité) ; chef appris : pas mieux mais 3-5× plus rapide ; Wolk et al. (arXiv
2211.15557) : attaquant non vu → ensembles −33 à −38 %, PPO réglé −64,5 %, hiérarchie HPPO +27 %. MoE : gain dû à la
tokenisation plus qu'à la spécialisation (Sokar 2024) ; gating appris = risque très élevé avec 2-3 crises. Récurrent :
Wood-Roberts-Zohren (arXiv 2105.13727) : ce sont les VARIABLES DE RUPTURE (CUSUM/BOCPD) qui améliorent le Sharpe d'1/3,
pas le LSTM. Ensembles : LEEP (Ghosh 2021) régularisés entre eux ; l'abstention compte plus que l'ensemble. GNN cyber
inductif (King 2025) généralise ; préférer des résumés invariants.
Local : DeepTrader NL:364-369 (unité marché LSTM+attention, récompense −MDD : 1971-1999 → 2000-2018, MDD 22,6 % contre
49,9 %), HRT NL:72-80 (3 niveaux), King cyber NL:486-489 (inductif généralise, transductif s'effondre), imitation d'un
professeur (Pippas, Velay, Dirichlet) ; aucune mesure locale de hiérarchie/récurrent/MoE sur régimes non vus.
Architectures proposées (internet) : 1 chef_lineaire (spécialistes = règles ×0,6/×1/×1,3, chef = logistique 15-20
paramètres sur z(4) + CUSUM, a priori 0,8 sur la règle, L2 forte) ; 2 ens_abstention (5 têtes sur tronc 4→16, bootstrap
par blocs, médiane, règle si écart) ; 3 rupture_residuel (P1 avec d=16 + colonnes CUSUM et « mois depuis la rupture ») ;
4 gru_court (GRU h=8 sur 6 mois, risque élevé). Local : 1 imitation de la règle puis résiduel ; 2 unité marché
DeepTrader ≤ 16 unités + récompense −drawdown ; 3 ensemble avec abstention ; 4 GRU ou 2 experts gating CUSUM, en dernier.
