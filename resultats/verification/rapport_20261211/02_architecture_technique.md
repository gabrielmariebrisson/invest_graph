# 02 — Architecture technique du modèle, telle que le CODE la fait (11/12/2026)

Lecture seule du code (`ig/`, `scripts/`, `config.yaml`) et des plans 00, 04, 05, 06, 09, 11. Aucun entraînement,
aucune évaluation, aucun résultat ≥ 2021 lu ni cité. **Le code prime sur le plan** : chaque écart est marqué
**[ÉCART]**. Références sous la forme `fichier:ligne` (état du dépôt au 11/12/2026, branche `master`, modification
non commitée de `ig/donnees/panneau.py` comprise).

Sommaire : §0 vue d'ensemble · §1 données → panneau · §2 scoreur · §3 politiques PPO · §4 règle fixe et mesures ·
§5 schéma du flux · §6 choix fragiles et questions pour l'état de l'art · §7 écarts plan/code (récapitulatif).

---

## 0. Vue d'ensemble et état des fichiers

| Élément | Fichier | Remarque |
|---|---|---|
| Panneau mensuel (données, graphe, contexte) | `ig/donnees/panneau.py` (2 260 lignes) | `construire()` l. 192-2131 ; lecture `Panneau` l. 2134-2260 |
| Encodeur commun (GNN + attention) | `ig/reseau.py` | utilisé par le scoreur et par l'ancien PPO complet |
| Scoreur supervisé | `ig/scoreur.py` | variantes définies dans `scripts/ablation_sources.py` l. 38-107 |
| Exécuteur (coûts, récompense) | `ig/env.py` | commun à tous les PPO |
| PPO complet (Δ par titre) | `ig/politique.py`, `ig/ppo.py` | **non utilisé** pour les résultats actuels (chemin historique, `scripts/entrainer_ppo.py`) |
| PPO réduit (m, c) | `ig/ppo_reduit.py` + `scripts/entrainer_ppo_reduit.py` | 6 variantes, 2 blocs |
| PPO v2 (correction de la règle) | `ig/ppo_v2.py` + `scripts/entrainer_ppo_v2.py` | 7 variantes (+ P3 CUSUM sans RL), 8 blocs |
| Périodes, verrou du test | `ig/periodes.py` | mois de **rendement** ; test verrouillé |

Dimensions du panneau actuel (en-têtes du `.npz`, sans charger les données) : M = 334 mois (1999-01 → 2026-10),
N = 937 entités (toutes celles qui ont été membres), **F = 398 caractéristiques**, 47 variables de contexte, 12
relations × 30 places, 5 attributs d'arête, 7 types de nœuds annexes (49 secteurs, 33 facteurs, 23 thèmes, 100
fonds, 26 banques, 4 régions, 2 nœuds État). `fin_autorisee` = 2022-12 (rendements calculés jusqu'à la fin de la
validation, test non chargé).

**Attention — cohérence des fichiers.** Le panneau sur disque (`donnees/derive/panneau.npz`, 11/12 09 h 02) contient
déjà la correction du flottant du 11/12 (`source_cap.flottant_meme_date` = 93 231 dans `panneau_meta.json`), alors que
le code correspondant **n'est pas commité** (`git status` : `M ig/donnees/panneau.py`, test non suivi
`tests/regression/test_flottant_meme_date.py`). Les notes des scoreurs (`scores_*.npz`, 10/12 20 h 45-21 h 28) et
tous les résultats PPO ont été produits sur le panneau **précédent** (ancien `w_idx`). Toute réévaluation sur le
panneau actuel mélange des notes apprises sur l'ancien réplicat et le nouveau réplicat. Le verdict de chaîne
(`resultats/journaux/verdict_chaine.txt`, 09/12) est plus ancien que le panneau : `entrainer_final.py` refuserait de
démarrer sans `SANS_VERDICT` (`scripts/entrainer_final.py:24-46`).

---

## 1. Données → panneau (`ig/donnees/panneau.py` et voisins)

### 1.1 Calendrier, périodes, verrou
- Mois de décision a : clôture du dernier jour de bourse d_a ; exécution à l'ouverture du jour suivant e_a
  (`panneau.py:251-263`, `d_idx`, `e_idx`). Un mois sans jour suivant est écarté.
- Périodes (`config.yaml:11-16`, `ig/periodes.py:51-65`) portées par le **mois de rendement** m = mois[a] + 1 :
  avant 2010-07 → aucune ; stress 2020-02 → 2020-06 ; entraînement ≤ 2020-12 ; validation 2021-01 → 2022-12 ;
  test ensuite. `premier_mois_attributs` = 2010-06 (sans WRDS, capitalisations XBRL représentatives à partir de mi-2010).
- Verrou : `ret`, `bench`, `cash` ne sont calculés que jusqu'à `fin_autorisee` (`panneau.py:935-954`,
  `periodes.py:27-31`). Ouvrir le test exige `ouvrir_test(decision=…)` et écrit `resultats/journal_test.jsonl`
  (`periodes.py:34-48`).

### 1.2 Univers (membres du S&P 500 par mois)
- Composition point-in-time : `donnees/brut/sp500/composants_maj.csv` (fja05680 : Clenow 1996-2019 + Wikipedia),
  dernière composition connue au plus tard le dernier jour du mois (`ig/donnees/univers.py:70-79`).
- Séries de cours, dans l'ordre : Yahoo (`prix.py` : `o` ouverture ajustée dividendes+splits, `c` clôture ajustée,
  `cs` clôture ajustée des seuls splits), Tiingo validées (`T:`), FNSPID validées par CRSP ou par le cours 13F
  (`F:`), Kaggle (`K:`) (`panneau.py:199-224`). Corrections manuelles : symboles repris (`corrections.csv`,
  `symboles_dates.csv`), renommages vérifiés (`renommages.csv`), alias « X-AAAAMM » fusionnés (`panneau.py:265-359`).
- Un symbole membre devient un nœud du mois a si sa série est valide à d_a, **si la clôture d_a ET l'ouverture e_a
  existent** (`panneau.py:381`) et si sa capitalisation de classe est calculable (`dispo`, `panneau.py:880`).
  Les absences sont journalisées par cause (`absences_membres.csv`, `panneau.py:875-879`).
- Plusieurs classes cotées d'une même société (GOOG/GOOGL…) : un seul nœud, la classe la plus échangée, avec la
  capitalisation de toutes les classes cotées (`panneau.py:784-801`).
- Membres sans aucun cours gratuit : exclus et comptés (DEC-33) → biais du survivant résiduel non nul.

### 1.3 Rendements, référence, liquidités, coûts
| Grandeur | Formule | Lignes |
|---|---|---|
| `ret[a,i]` | O(e_{a+1}) / O(e_a) − 1 (ouvertures ajustées) ; titre disparu en cours de mois : dernière clôture connue / O(e_a) − 1, **puis 0** (pas de rendement de radiation, pas d'intérêt) ; sans clôture : 0 | `panneau.py:951-964` |
| `bench[a]` | ^SP500TR : ouverture reconstruite = clôture de la veille × (ouverture SPY / clôture SPY de la veille) (DEC-72) ; repli sur l'ouverture publiée | `panneau.py:943-949, 965` |
| `cash[a]` | (1 + IRX_{d_a}/100)^{1/12} − 1 | `panneau.py:950, 966` |
| `spread[a,i]` | (10 − 8 × rang_pct(log cap_classe)) pb : 2 pb pour la plus grosse, 10 pb pour la plus petite | `panneau.py:2096-2101`, `config.yaml:73-79` |

Aucun impact de marché, aucune commission (DEC-36) ; frais = spread × montant échangé, dans chaque sens.

### 1.4 Réplicat d'indice `w_idx` (capitalisation de classe × flottant)
1. **Comptes SEC connus à d_a** (`panneau.py:389-523`) : faits XBRL `sec_faits.parquet`, valeur la plus récente
   **déposée avant** la décision (`sec.connue_a`). Postes de bilan périmés effacés (> 300 j pour dette courante et
   emprunts courts, > 550 j sinon, `:429-445`) ; HTM et sa juste valeur exigées du même bilan (`:446-451`).
2. **Capitalisation de l'entreprise `cap_firme`** (`:620-717`) : pour chacune des 3 sources d'actions (page de garde
   `sh_dei`, bilan `sh`, moyenne pondérée `nsh`), cap = cours brut(d_a) × actions × vrais splits entre la date
   d'effet (max(dépôt, fin)) et d_a ; filtre de plausibilité (1e8 ≤ cap ≤ 2e13 et 1 ≤ cap / volume quotidien moyen
   63 j ≤ 5 000) ; **médiane** des sources plausibles ; repli sur le flottant publié ramené au cours du jour. Saut
   > ×2 par rapport à la médiane des 24 mois passés corrigé sauf confirmation (2 sources à 15 %, CRSP, total 13F)
   (`:682-715`). Cours brut = `cs` × splits Yahoo postérieurs (`:531-544`) ; splits « faux » (scissions) corrigés
   par `splits_corriges.csv` (`:236-248`).
3. **Capitalisation de la classe cotée `cap_classe`** (`:718-783`, DEC-74) : (i) CRSP par classe (base
   Backus-Conlon-Sinkinson 1999 T1 → 2017 T3, visible 45 j après le trimestre, ≤ 200 j, prix CRSP à 5 % du nôtre,
   `:558-612`) ; (ii) sinon cap SEC × médiane du rapport classe/entreprise des 6 derniers mois CRSP, si le nombre
   d'actions n'a pas bougé de plus de 30 % ; (iii) sinon une classe → cap entreprise, plusieurs → prorata du volume
   en dollars ; (iv) dernier CRSP prolongé ≤ 3 ans. Puis **prioritaire** : actions par classe des pages de garde SEC
   pour les sociétés listées dans `classes_actions.csv` (≤ 460 j, rejet si périmé et < ½ cap SEC, `:802-856`).
4. **Coefficient de flottant** (`:891-921`) :
   - **Correction du 11/12 (non commitée)** : le flottant publié (dei:EntityPublicFloat, en $, mesuré à la fin du T2
     fiscal) est divisé par la capitalisation **au jour du flottant** = cours brut(jour du flottant) × actions de cette
     même date : bilan à ± 45 j, sinon moyenne pondérée à ± 45 j, sinon page de garde ≤ 120 j **avant** (une page de
     garde postérieure peut suivre une fusion), actions > 5 M, déposées avant d_a (`:465-490`) ; ramenées aux
     splits entre les deux dates ; gardé seulement si 0,2 ≤ f ≤ 1,3 (`:661-670`). Avant : f = flottant ramené au
     cours du jour / cap du jour, qui divisait par les actions du DERNIER dépôt (≈ 0,5 pendant 15 mois après une
     fusion ou une émission : FIS, GPN, RTX, TFC, IR 2019-2020).
   - Sinon ancien rapport `cap_fl / cap_firme` (`:897`).
   - Unité fausse : hors [0,3 ; 1,05] essayé × 1 000 puis × 1 000 000, sinon inconnu (`:902-908`).
   - Report de la dernière valeur ≤ 15 mois, **borné à [0,3 ; 1,0]**, inconnu → 1 (`:909-920`).
     **[ÉCART interne]** le commentaire `:891-892` dit « borné à [5 %, 100 %] » ; le code borne à [0,3 ; 1,0].
5. `w_idx = cap_classe × flottant` sur `dispo`, normalisé à 1 par mois (`:921, 932`). Alerte si poids / part de
   capitalisation < 0,3 (`:923-931`).
   - Ce réplicat n'est **pas** la pondération S&P (IWF propriétaires de S&P, date de rebalancement trimestrielle,
     actions S&P) : son écart à l'indice réel est une hypothèse ouverte (plan/11 §9, H3).

### 1.5 Caractéristiques X (398 colonnes) : groupes, normalisation, NaN

**Normalisation commune** : chaque valeur brute → **rang en coupe** parmi les titres `dispo` du mois, de −0,5 à +0,5
(rang moyen pour les ex æquo), **NaN → 0** (rang médian), titres non disponibles → 0 (`_rang`, `panneau.py:71-79` ;
boucles `:1134-1150`, `:1774-1782`, `:1914-1920`). Les drapeaux valent ±0,5. Aucune information de niveau (le
rang efface l'échelle et l'époque, 09 §3.3). Valeurs brutes gardées à part pour l'affichage (`panneau_brut.npz`,
`:1925-1936, 1975`), jamais lues par le modèle.

| Groupe | Colonnes (nombre) | Construction | Lignes |
|---|---|---|---|
| Prix T-02 | mom_1, mom_3, mom_6_1, mom_12_1, vol_1m, vol_12m, beta_12m, idio_12m, max_1m, skew_12m, haut_52s, liquidite (12) | clôtures ajustées ≤ d_a ; fenêtres 21/63/126/252 séances ; bêta et vol. idio. sur 252 j vs ^SP500TR, exigent ≥ 120 obs. | `:968-1007` |
| Fondamentaux T-01/07/08/09/13/14 | taille, bm, ep, sp, cfp, ebitda_ev, ebit_ev, fcf_ev, dette_nette_ebitda (EBITDA ≤ 0 → NaN), dette_nette_actifs, couverture_interets (bornée ±100), levier (hors loyers), gp_actifs, marge_op, roe (si FP > 2 % actifs), cfo_actifs, conversion_fcf, accruals, non_monetaire, croissance_ca, croissance_actifs, emission_actions (actions implicites 12 mois), capex_actifs, acceleration_ca, effet_ciseaux, marge_brute, stabilite_marge, sga_ca, rd_ca, revenus_differes_ca, dette_a_refinancer_24m, credit_disponible_actifs, loyers_ca, depreciations_actifs, restructuration_ca, goodwill_actifs, rachats_capitalisation, rendement_dividende, publicite_ca, stocks_actifs, depots_actifs, pertes_latentes_fonds_propres (42 gardées) | ratios sur comptes connus à d_a ; bornes de vraisemblance → NaN (`BORNES`) | `:1009-1094` |
| Neutres au secteur | bm, ep, sp, cfp, ebitda_ev, ebit_ev, fcf_ev en rang **dans le secteur FF49** si ≥ 10 titres (sinon global) (7) | `_rang_secteur` | `:82-88, 1143-1144` |
| Drapeaux de base | a_comptes, a_historique_12m, a_marge_brute, a_ebitda, a_dette, ebitda_negatif (6) | présence | `:1090-1094, 1145-1149` |
| OSAP (Open Source Asset Pricing) | 170 signaux `osap_*` + `a_osap` | par PERMNO, mois de décision = `yyyymm` OSAP ; signaux gardés si couverture ≥ 30 % sur 2010-06 → 2020-12, au plus 250 | `:1743-1784`, `config.yaml:25-26` |
| Détention 13F | part_institutionnelle, part_indicielle, concentration_detenteurs, nb_detenteurs, flux_institutionnels_3m, rotation_detenteurs, flux_detenteurs | trimestre visible à rdate + 45 j, report | `:1340-1357, 1794-1808`, `en_main.detenteurs` |
| Événements 8-K | evt_resultats, evt_contrat, evt_fin_contrat, evt_acquisition_cession, evt_dette, evt_depreciation_restructuration, evt_dirigeants, evt_retraitement_auditeur, evt_alerte, evt_communication, evt_total, evt_operation_annoncee, evt_annonce_sortie_indice, jours_depuis_resultats | `plus.evenements_8k` (365 j) | `:1809-1823` |
| Vente à découvert FINRA, FTD | vad_part_capital, jours_couverture_vad, part_volume_vad, ftd_valeur_cap, ftd_anormal | | `:1824-1826, 1890` |
| Brevets, réseau | brevets_12m, influence_clients (PageRank sur le graphe fournisseur → client du mois, 50 itérations, amortissement 0,85), concentration_clients, banques_preteuses, participations_membres | | `:1827-1854` |
| Valorisation PE, cycle | score_lbo, croissance_implicite, roic, bfr_ca, surprise_resultats (SUE), beta_ventes_pib (PIB au millésime ALFRED) | `en_main.*` | `:1856-1869` |
| Géographie, dette, segments | part_ca_hors_usa, part_ca_europe, part_ca_asie, part_ca_ameriques_hors_usa, part_dette_taux_variable, nb_segments, concentration_segments, dispersion_marges_segments, couverture_change_ca, couverture_taux_dette | | `:1870-1872` |
| Texte et concurrence | similarite_totale_concurrents, similarite_10k, similarite_10k_risques, similarite_10k_gestion, variation_longueur_10k (Lazy Prices), fluidite_produits, avantage_marque/brevets/reseau/cout/reglementaire, client_etat | dictionnaires, sans LLM | `:1875-1885` |
| Initiés, âge, IPO, médias | achats_inities_6m, ventes_inities_6m, mois_depuis_ipo, age_entreprise, ipo_capital_risque, ipo_double_classe, articles_1m, attention_anormale | FNSPID : entreprise mesurée seulement si ≥ 1 article chacun des 12 mois précédents | `:1615-1652, 1878-1884` |
| Main-d'œuvre, prix, relatif | effectifs_par_mdollar, qcew_* (3), ppi_* (2), bm/ep/sp/marge_op/croissance_ca_tnic (5), decote_somme_parties, regles_secteur_12m, regles_significatives_secteur_12m, contrats_federaux_ca | | `:1886-1895` |
| Expositions (bêtas) | 57 `expo_*` : 33 facteurs (taux, pente, crédit, pétrole, VIX, dollar, courbure, gaz, cuivre, devises, taux 3 m / 2 a, Cboe, CFTC, macro ALFRED), expo_secteur, 8 thèmes OSAP, 13 thèmes JKP, 2 AQR | bêta du rendement **hors marché** sur 60 mois (≥ 24), à partir de R_m connu à la décision | `plus.expositions` (`plus.py:566-589`), `panneau.py:1896-1902` |
| Rendements des voisins | voisins_r1_{clients, fournisseurs, tnic, brevets, co_mentions, actionnaires_communs, correlation}, voisins_r12_{clients, fournisseurs, tnic} (10) | Σ_j w_ij r_j / Σ_j w_ij (w = rang de force), r = mom_1 ou mom_12_1 connus à d_a | `:131-159, 1903` |
| Retournement, saisonnalité | retournement_secteur_1m (mom_1 − moyenne FF49), saisonnalite_meme_mois (moyenne des mêmes mois calendaires, 10 ans, ≥ 3) | | `:162-189, 1904` |
| Drapeaux ajoutés | a_13f, a_vad, a_notes_clients, a_ca_geo, a_expositions, a_brevets, a_voisins_clients, a_voisins_fournisseurs, a_voisins_brevets (9) | présence | `:1906-1919` |

**Nettoyage des colonnes** (`:1937-1975`), calculé sur 2010-01 → 2020-12 seulement : retirées si vides à > 90 %
(sauf colonnes bancaires et de voisins), constantes, ou redondantes (|corrélation des rangs| > 0,95, un mois sur six ;
la colonne OSAP part en premier). 16 colonnes retirées dans le panneau actuel (dont engagements_achat_ca,
carnet_ca, part_non_annulable, fcf_ev_avant_sbc, 7 signaux OSAP).

**Retrait de sources** (`Panneau.SOURCES_RETIRABLES`, `:2139-2193` ; application `:2212-2257`) : une source retirée
met ses colonnes à 0 (drapeaux à −0,5), **les colonnes restent des entrées constantes** ; ses relations à −1, ses
liens annexes à 0, son contexte à 0. La source `voisins_rendements` (variantes « sans voisins ») ne retire **que les
13 colonnes** de rendements de voisins et leurs drapeaux, **aucune relation** (`:2176-2177`).

### 1.6 Contexte macro `ctx` (47 colonnes) — lu par le PPO seulement
| Bloc | Colonnes | Mise à l'échelle | Lignes |
|---|---|---|---|
| Marché (12) | sp_1m (×10), sp_3m (×5), sp_12m (×2), vol_sp_1m (écart-type des log-rendements quotidiens de ^SP500TR sur 21 j × 50), vix (/20 − 1), vix_var_1m (/10), taux_court (IRX/5), taux_long (TNX/5), pente (/2), pente_var_12m (/2), eurusd_12m (×5), dispersion_1m (écart-type en coupe de mom_1 × 10) | constantes à la main | `:1977-1989` |
| Macro ALFRED (millésime connu à d_a) | chomage, chomage_var12, inflation_12m, production_12m (+ _connu), conditions_financieres (NFCI, + _connu), cli_usa/chine/japon/allemagne/royaume_uni (CLI OCDE − 100), cli_connu | report de la dernière valeur publiée, 0 + drapeau avant le premier millésime | `:1993-2047` |
| Autres (`plus.contexte`, `en_main`) | ecart_credit, ecart_credit_var12, petrole_12m, cuivre_12m, yuan_12m, dollar_12m, depenses_federales_12m, dette_publique_pib, gpr, gpr_actes, gpr_menaces, gpr_var12, regime_fnspid, cape, cape_rendement | | `:2048-2055` |
| Régimes de disponibilité | regime_vad, regime_loyers_asc842, regime_ca_geo, regime_13f, regime_osap, regime_tnic, regime_brevets (part des membres ayant la donnée) | | `:2056-2074` |
Trous → dernière valeur antérieure (`ffill`), puis 0 (`:1990-1992`). **Le scoreur ne lit pas `ctx`** (le `Lot` n'a pas
de champ contexte, `reseau.py:20-32`) **[ÉCART]** avec 04 §1.1 et 09 §9.1, qui lui donnent les nœuds facteurs : seule la
variante GNN reçoit l'état des facteurs, par les nœuds annexes (§1.7).

### 1.7 Nœuds annexes (non-entreprise) — `ig/donnees/noeuds_annexes.py`
Chaque type t fournit un état Z_t [M, K_t, f_t] et des liens W_t [M, N, K_t] (poids éventuellement signés).
| Type | K | État (f) | Lien entreprise → nœud | Lignes |
|---|---|---|---|---|
| secteur | 49 | rendements FF49 (French) 1, 3, 12 mois (3) | 1 si appartenance FF49 datée | `noeuds_annexes.py:46-52` |
| facteur | 33 | variations 1, 3, 12 mois, divisées par leur écart-type sur les mois ≤ 2020-12 (3) | rang **signé** de `expo_<facteur>` ∈ [−0,5 ; 0,5] | `:53-69` |
| theme | 23 | rendements 1, 3, 12 mois (3) | rang signé de `expo_theme_*` | `:70-77` |
| fonds | 100 | rang de taille, rotation, flux du gérant 13F visible (rdate + 45 j, ≤ 200 j) (3) | part de la valeur 13F de l'entreprise détenue par le gérant | `:78-111` |
| banque | 26 | taille, dépôts/actifs, Tier 1, pertes latentes/FP, croissance des prêts 12 m, part non assurée, drapeaux Y-9C / Call (8) ; visible fin de trimestre + 60 j, ≤ 200 j | 1 si banque prêteuse nommée (Notes SEC « banque », 8-K 1.01/2.03) dans les 15 mois | `:146-239` |
| region | 4 | marché régional 1, 3, 12 mois (JKP), GPR, connu, WEO du FMI (5) (10) | part du CA dans la région ; États-Unis = 1 − part hors É.-U. (1 si non publié) | `:242-361` |
| etat | 2 (Défense, civil) | croissance 3 m et 12 m des obligations fédérales, part des membres, connu (4) ; visible fin de trimestre + 3 mois, 8 trimestres contigus | obligations 12 mois / CA, ≤ 1 | `:364-479` |

### 1.8 Graphe : groupes et 12 relations

**Groupes « même groupe »** (`secteur` [M, N, 3], `panneau.py:1414`) : (0) FF49 daté (SIC du dernier 10-K déposé
avant la décision, en-têtes SRAF ; repli sur le SIC **actuel** de la SEC, compté `secteur_repli_sic_actuel`,
`:1096-1119`), fusionné en FF12 (code 100 + n) si < 10 membres dans le mois (`:1120-1132`) ; (1) ville du siège
(dernier 10-K) ; (2) zone métropolitaine CBSA (code postal du dernier 10-K) (`:1379-1413`).

**Relations à k voisins** (ordre `RELATIONS_ORDRE`, `:134-135` ; empilement `:1679-1697`, `voisins` [M, N, 12, 30]) :

| # | Relation | Nature, sens | Force brute | Construction et filtres | Date de connaissance | Places | Lignes |
|---|---|---|---|---|---|---|---|
| 0 | correlation | sans sens (non symétrisé : top-k par ligne) | corrélation des résidus quotidiens hors marché (bêta simple sur ^SP500TR), standardisés | 252 j ≤ d_a, titres ≥ 80 % de jours ; top-k > 0 | d_a | 5 | `:1152-1174` |
| 1 | tnic | concurrents | score TNIC Hoberg-Phillips | paires de membres (CIK, prédécesseurs inclus) ; top-k | exercice y utilisable au 1er juillet y+1 ; après la dernière année publiée : dernière année | 5 | `:1176-1211` |
| 2 | brevets | technologie | cosinus des classes CPC (KPSS) sur 5 ans | ≥ 20 brevets (`config.yaml:42-43`) | année de décision − 1 | 5 | `:1246-1286` |
| 3 | clients | orientée i → son client j | part des ventes publiée ; 0,0999 si non publiée ; clients < 5 % retirés | Notes SEC + liens lus par Fino1 dans le texte (`en_main.liens_texte`) ; top-30 par (force, récence) | acceptation du dépôt < d_a ; expire à 15 mois ou si un 10-K plus récent ne le cite plus | 30 | `:1415-1522` |
| 4 | fournisseurs | sens inverse du même lien | idem | idem | idem | 30 | idem |
| 5 | contrats | symétrique | nb d'accords 8-K 1.01 de la paire + log(1 + montant M$) (Fino1, citation vérifiée) | contreparties non bancaires membres | 15 mois avant d_a | 30 | `:1499-1508` |
| 6 | amont_vtnic | orientée : fournisseurs probables | score VTNIC (Fresard-Hoberg-Phillips) | top-k de la transposée | comme TNIC | 5 | `:1212-1245` |
| 7 | aval_vtnic | orientée : clients probables | idem | top-k | comme TNIC | 5 | idem |
| 8 | dirigeants_communs | symétrique | nombre de personnes partagées (puis récence) | formulaires 3/4/5 ; « personne » liée à > 5 membres écartée | dépôt dans les 18 mois avant d_a | 30 | `:1523-1568` |
| 9 | evenements | symétrique | Σ 0,5^(âge en mois), retirée sous 0,05 | 8-K 1.01 (fusion, rachat, scission), 2.01, 1.02 entre membres non bancaires | acceptation < d_a | 30 | `:1569-1614` |
| 10 | co_mentions | symétrique | nombre d'articles citant la paire (articles de 2 à 5 membres) | FNSPID, 3 derniers mois | article utilisable le lendemain | 30 | `:1615-1678` |
| 11 | actionnaires_communs | symétrique | FCAP d'Antón & Polk sans gérants indiciels ni passifs (part active < 0,30 et ≥ 300 membres) | top-k sur FCAP > 0 (`treize_f.voisins`) | première décision ≥ rdate + 45 j, dépôt (fdate) ≤ cette date | 5 | `:1287-1378`, `treize_f.py:292-334` |

**Poids lus par le modèle** (`:1698-1716`) : force brute → **rang centile par relation et par mois, dans ]0, 1]** ;
liens de force ≤ 0 retirés. La force brute est gardée pour l'affichage (`poids_v_brut`). **[ÉCART]** avec 04 §1.1 et
09 §4.1 (« poids d'arête signés ») : aucun poids d'arête n'est négatif ; seules les corrélations positives
survivent ; le signe d'un effet ne peut venir que du MLP qui reçoit le message (§2.2).

**Attributs d'arête** [M, N, 12, 30, 5] (`noeuds_annexes.py:114-143`, appel `panneau.py:1717-1732`) : ancienneté
(mois consécutifs / 36, ≤ 1) ; variation du rang de force sur 12 mois ; âge de l'information (mois depuis le dépôt
source / 15, ≤ 1 ; 0 pour les liens recalculés chaque mois) ; pour clients et fournisseurs, part des revenus du
fournisseur et part des coûts du client (« SPLC ») ; float16.

---

## 2. Scoreur (`ig/scoreur.py`, `ig/reseau.py`)

### 2.1 Entrées : le `Lot`
`lot_numpy` (`scoreur.py:79-83`) : x [T, N, F] (rangs), masque = `dispo` [T, N], groupes [T, N, 3], voisins
[T, N, 12, 30], poids [T, N, 12, 30], attributs [T, N, 12, 30, 5], annexes = 7 couples (Z, W) (`lot_annexes`,
`:70-76`). T = nombre de mois du lot (toute la fenêtre d'entraînement d'un coup).

### 2.2 Architecture (`Scoreur`, `scoreur.py:28-50` ; `EncodeurGraphe`, `reseau.py:96-164`)
| Couche | Définition exacte | Lignes |
|---|---|---|
| Entrée | MLP par nœud : Linear(F, d) → GELU → Linear(d, d) (Dropout avant et au milieu si `dropout` > 0) ; × masque | `reseau.py:108-110, 133` |
| Bloc b (× `blocs`, 1 par défaut) — partie GNN (si `gnn`) | messages : h lui-même ; pour chaque groupe g, **moyenne des AUTRES membres disponibles du même groupe** (`message_secteur`, sommes par `index_add`) ; pour chaque relation r, **moyenne pondérée** des voisins disponibles avec poids = \|rang de force\| × porte 2σ(a_r · attributs) (porte linéaire 5 → 1 par relation, **initialisée à 0** → 1) (`message_voisins`) ; pour chaque type annexe, nœuds encodés par un MLP propre (f_t → d → d, GELU) puis Σ_k W_ik z_k / Σ_k \|W_ik\| (`message_annexe`) ; plus un **drapeau de présence** par message. Fusion : h ← h + MLP_rel(concat[h, 22 messages, 22 présences]) avec MLP_rel = Linear((1+22)·d + 22, d) → GELU → Linear(d, d). **Pas d'attention par type d'arête, pas de normalisation sur cette branche, résiduel simple, 1 saut.** | `reseau.py:35-70, 111-122, 135-151` |
| Bloc b — attention libre (si `attention`) | pré-norme : z = LayerNorm(h) ; MultiheadAttention(d, **1 tête**) entre toutes les entreprises du MÊME mois (clé masquée hors univers), h ← h + att ; h ← h + FFN(LayerNorm(h)), FFN = Linear(d, 2d) → GELU → Linear(2d, d) ; pas de dropout dans l'attention ; aucun encodage de position (invariant aux permutations) | `reseau.py:123-128, 152-162` |
| Sortie | h × masque → tête Linear(d, 1) ; si `melange_lineaire` α > 0 : s = (1 − α)·tête + α·Linear(F, 1)(x) ; puis **s = 3 · tanh(s / 3)** (borne ±3, `S_MAX`) ; × masque | `scoreur.py:33-50` |

**Variantes** (réglages dans `scripts/ablation_sources.py:38-107` ; base `_D32 = {dim 32, ridge 1e-3, epoques_suite 15}`, l. 50) :
| Variante | gnn | attention | d | α linéaire | sources retirées | Paramètres (F = 398) |
|---|---|---|---|---|---|---|
| `m_d32_lin50_sans_voisins` (L) | non | oui | 32 | 0,5 | `voisins_rendements` | 22 800 |
| `m_d32_sans_voisins` (S) | non | oui | 32 | 0 | `voisins_rendements` | 22 401 |
| `m_gnn_d32_lin50` (G) | oui (3 groupes, 12 relations, 7 annexes, portes) | oui | 32 | 0,5 | aucune | 56 920 |
| `complet` (réf. historique) | oui | oui | 64 | 0 | aucune | 194 889 |
« sans GNN » = **MLP + transformeur 1 bloc 1 tête** sur les rangs : aucune arête, aucun nœud annexe, aucun contexte
macro. Les colonnes de rendements de voisins restent des entrées dans L et S… sauf qu'elles y sont neutralisées
(« sans voisins ») : L et S n'utilisent **aucune** information de graphe. **[ÉCART]** avec 04 §1.1 / 09 §9.1 : d = 32
et FFN 64 au lieu de 256 ; 1 bloc ; aucune attention par type de relation.

### 2.3 Portefeuille à partir des notes : `poids_depuis_notes` (`scoreur.py:86-88`)
w = softmax_i( log max(w_idx,i, 1e-12) + s_i ) sur le masque (−1e9 ailleurs). Long seul, centré sur le réplicat
(s = 0 → w = w_idx) ; effet **multiplicatif** : w_i ∝ w_idx,i · e^{s_i}.

### 2.4 Perte `perte_ir` (`scoreur.py:91-105`), objectif « ir » (défaut, `config.yaml:64`)
Pour chaque mois t de la fenêtre :
- e_t = Σ_i w_t,i r_t,i − Σ_i w_idx,t,i r_t,i (r NaN → 0 ; référence = **réplicat**, pas ^SP500TR) ;
- rot_t = Σ_i |w_t,i − w_{t−1},i| · spread_t,i si t − 1 est le mois consécutif dans le lot, 0 sinon (cible à cible,
  **sans la dérive** des poids) ;
- e_t ← e_t − `turnover_pen` · rot_t (turnover_pen = 1, `config.yaml:63`) ;
- perte = − mean(e) / (std(e) + 1e-4) (écart-type non biaisé de torch) ; variante « décroissance » : moyenne et
  écart-type pondérés par 2^{−(t_max − t)/demi_vie}.
Autres objectifs codés, non retenus : « rang » (−IC de Pearson entre la note et le rang gaussien du rendement
résiduel au secteur, `:108-145`), « mixte » (λ_rang = 0,7), pénalité de lissage (`:148-156`), cible multi-horizon
(`:159-172`), portefeuille additif κ (`:175-190`).

### 2.5 Optimisation (`entrainer`, `scoreur.py:200-271`)
- AdamW, lr = 1e-3, **weight_decay = 100 × ridge** (= 0,1 pour d32 ; 0,01 au défaut) (`:232`) ;
- **lot plein** : toute la fenêtre (36 à 60 mois × ~500 titres) en un seul pas par époque ; `clip_grad_norm` 1,0 ;
- époques : 150 au premier modèle, puis **démarrage à chaud** du modèle du mois précédent avec 15 époques (d32) /
  30 (défaut) (`:248`, `:306-307`) ; `evaluation_walk_forward.py` : 2 × epoques_suite (`:56`) ;
- aucune validation interne, aucun arrêt anticipé (option `arret_anticipe` non utilisée par L/S/G) ; dropout 0.

### 2.6 Walk-forward (fenêtres, réentraînement, purge)
- `mois_entrainement(a)` (`scoreur.py:193-197`) : mois b < a dont le mois de rendement b + 1 est « entrainement » et
  ≤ mois[a] ; les **60 plus récents** (`fenetre_mois`), fenêtre croissante dès 36 (`fenetre_min_mois`). Les mois de
  stress (rendements 2020-02 → 06) sont sautés ; aucune purge ni embargo entre la fenêtre et le mois prédit.
- `plan_walk_forward` (`:312-333`) : un réentraînement **chaque mois** jusqu'au gel (`geler_apres` = 2020-12), puis le
  dernier modèle note tous les mois suivants lisibles (validation) sans rien apprendre. Premier mois noté : 2013-06
  (36 mois de fenêtre depuis 2010-06).
- Parallélisme : une graine = une tâche (`_tache`, `:298-309`), graine torch = graine × 1 000 + k.

### 2.7 Graines et combinaison (`agreger`, `scoreur.py:362-375`)
Pour chaque graine et chaque mois : **z-score en coupe** des notes brutes parmi les titres disponibles ; note =
moyenne des z-scores entre graines ; σ = écart-type entre graines. Fichiers finaux : `donnees/derive/scores_<v>.npz`
(`brut` [30, 334, 937], `note`, `sigma`, `sans`), **30 graines** (`scripts/entrainer_final.py:35`) **[ÉCART]** avec
04 §1.1 (10 graines). Conséquence importante : l'amplitude des notes apprise par la perte (après frais) est
**remplacée** par une amplitude fixée par le z-score puis réduite par la moyenne entre graines ; « m = 1 » (scoreur
seul, §3) désigne cette échelle-là, pas l'échelle entraînée. L'ablation par graine (`ablation_sources.py:207-215`)
mesurait au contraire les notes **brutes** pour l'objectif « ir ».

### 2.8 Mesures du scoreur (ablation, tableau final, `evaluation_walk_forward.py`)
`mesurer` (`ablation_sources.py:134-157`) et `evaluation_walk_forward.py:61-76` : univers d = dispo **et ret fini**,
w = softmax(log w_idx + note), w_i^idx renormalisé sur d ; e = w·r − w_idx·r − Σ|w − w_prec|·spread (mois
consécutifs) ; excédent/an = 12 · mean(e) (arithmétique) ; IR = mean/std · √12 ; IC = moyenne des Spearman mensuels.
Tableau final (`scripts/tableau_final.py:49-110`) : mêmes mesures sur les notes combinées, contrôle négatif (notes
permutées en coupe, 10 tirages), sous-périodes 2013-16 / 2017-20, régimes (vol_sp_1m ≥ ou < médiane), IC des
entrées récentes (< 24 mois), IR par graine.

---

## 3. Politiques de gestion (RL)

### 3.1 Exécuteur et récompense (`ig/env.py:18-74`), commun à tous les PPO
- `reset(a)` : poids = w_idx[a], c = 0, V = 100 000 € × (1 − 0,5 %) (`:27-32`).
- `pas` : poids cibles sur `dispo` (un titre sorti de l'univers est vendu, spread 10 pb) ; ordre < 10 € annulé ;
  achats réduits au prorata si les liquidités manquent ; frais = Σ|Δw|·(spread + frais_test) ; valeur
  tot = Σ w1(1 + r) + (c1 − frais)(1 + cash) ; **r = log(tot) − log(1 + bench)** (bench = ^SP500TR) ; les poids
  dérivent avec les rendements (`:34-74`). Conforme à 05 §1.1. Aucun terme de rotation, de risque ou de professeur.
- Échelle : récompense × 100 (`echelle_recompense`, `config.yaml:100`) dans `avantages`.

### 3.2 Avantages (`ig/ppo.py:66-92`), communs
- **Piste S1** : `freres` = 4 chaînes partent du même mois et vivent les mêmes rendements ; récompense de chacune −
  moyenne des AUTRES frères vivants au même pas (`:74-80`).
- GAE : δ_t = R_t + γ V(s_{t+1}) − V(s_t) ; A_t = δ_t + γλ A_{t+1} si la chaîne vit encore ; bootstrap V à la
  troncature (chaîne sortie des mois autorisés : valeur 0 dans PPO réduit / v2, « protocole strict »,
  `ppo_reduit.py:122-133`, `ppo_v2.py:292-303`) ; cible du critique = A + V.
- Mise à jour : avantages normalisés par lot ; perte = −min(ρA, clip(ρ, 1 ± 0,2)A) + 0,5·(V − cible)² (− entropie
  en v2) ; arrêt de la mise à jour si KL approx. (ρ − 1 − log ρ) > 1,5 × 0,015 ; `clip_grad_norm` 0,5 ; Adam.
- Collecte par itération : 16 mois de départ × 4 frères = 64 chaînes de 12 mois (≤ 768 transitions).

### 3.3 Fonction de poids du PPO réduit / v2 : `poids(note, w_idx, dispo, m, c)` (`ppo_reduit.py:41-47`)
w_i ∝ w_idx,i · exp(m · note_i) sur `dispo` (softmax), puis × (1 − c) ; liquidités c. m = 0 → réplicat, m = 1 →
« scoreur seul » (sur l'échelle des notes combinées, §2.7). Pas de vente à découvert : m < 0 parie contre le scoreur.

### 3.4 PPO réduit (`ig/ppo_reduit.py`, `scripts/entrainer_ppo_reduit.py`)
- **Observation** (`:29-38`) : `ctx` complet (47, **non normalisé**), part de liquidités actuelle, σ moyen entre
  graines sur les titres disponibles → 49 entrées (4 en `obs_reduite` + 2).
- **Acteur** (`:50-97`) : tronc Linear(f, d) → Tanh → Linear(d, d) → Tanh ; tête μ = Linear(d, 2) (poids 0 ; biais
  = [logit de la position de m = 1 dans [m_min, m_max], −6]) ; log σ appris (2), init −1, borné [−4 ; 0,5].
  **Critique** séparé : Linear(f, d) → Tanh → Linear(d, 1). d = 32 (64 en libre) ; 4 357 paramètres (base).
- **Décodage** (`:89-97`) : m = m_min + (m_max − m_min)·σ(x₀) ; c = c_max·σ(x₁) (c_max = 1, `config.yaml:70`) ;
  « residuel » : m = m_règle · (1 + 0,3·tanh x₀). log π calculé sur l'action **brute** x (gaussienne non censurée).
- Hyperparamètres : lr 3e-4 (Adam, constant), 300 itérations, γ = 0,95, λ = 0,95, 4 époques, mini-lots 64, pas
  d'entropie, chaînes 12 mois.
- **Variantes** (`entrainer_ppo_reduit.py:29-39`) : base (m ∈ [0, 2], c ≤ 100 %) ; obs_reduite (4 colonnes vol_sp_1m,
  vix, vix_var_1m, dispersion_1m) ; sans_liq (m ∈ [0,5 ; 1,5], c = 0) ; residuel (règle × (1 ± 0,3), c = 0) ; libre
  (m ∈ [−1, 4], d 64, log σ −0,5) ; libre_long (libre + 600 itérations + chaînes 24 mois).
- **Protocole** : 2 blocs (décisions 2013-2016, 2017-2020), purge 12 mois de part et d'autre ; le PPO apprend sur
  l'autre bloc seulement (≈ 30 mois, dont des mois POSTÉRIEURS au bloc évalué pour le bloc 2013-2016) (`:27, 40, 73-91`).

### 3.5 PPO v2 (`ig/ppo_v2.py`, `scripts/entrainer_ppo_v2.py`)
Toutes les variantes partent de la **règle fixe** m_règle = min(1, σ_c / vol_sp_1m) (§4.1) et n'apprennent qu'une
correction ; c = 0 toujours.

**Observation** (`Norme`, `ppo_v2.py:35-91`) : z = (ctx[vol_sp_1m, vix, vix_var_1m, dispersion_1m] − μ)/σ, μ et σ
calculés sur les mois d'apprentissage du pli (NaN → 0 après standardisation), + σ moyen entre graines ; option CUSUM
(+3) : S_t = max(0, S_{t−1} + z_vol − 0,5) par segment de mois consécutifs, sorties (min(S/4, 3), alerte S > 4, mois
depuis le début de l'alerte / 12 ≤ 2) (`:51-69`) ; « chef » : z(vol, vix, dispersion) + S/h + alerte = 5 entrées.

| Classe | Réseau acteur | Critique | Action et décodage | Lignes |
|---|---|---|---|---|
| `PolitiqueContinue` (P1, P4, A, A+dd) | Linear(f, d) → Tanh → Linear(d, d) → Tanh → Linear(d, 1) ; init orthogonale (√2 ; tête 0,01) ; log σ init −0,7, borné [−3 ; 0,5] | Linear(f, d) → Tanh → Linear(d, 1) (gain 1) | gaussienne sur x ; m = m_règle·(1 + 0,3·tanh x) | `:101-131` |
| `PolitiqueDiscrete` (P2) | même tronc → Linear(d, 3), biais log(0,1 ; 0,8 ; 0,1) | idem | catégorielle ; m = m_règle × {0,7 ; 1 ; 1,3} ; évaluation : argmax | `:134-166` |
| `PolitiqueChef` (B) | **Linear(5, 3)** seul (W nul, biais log(0,1 ; 0,8 ; 0,1)) = 18 paramètres | Linear(5, 8) → Tanh → Linear(8, 1) | catégorielle sur 3 spécialistes fixes {0,6 ; 1 ; 1,3} × m_règle ; **évaluation = espérance du mélange** (Σ π_k·niveau_k), alors que l'apprentissage tire une action | `:169-198` |
| `PolitiqueEnsemble` (C) | tronc partagé f → 16 → 16 (Tanh), 5 têtes Linear(16, 1) (gain 0,01), un log σ par tête | Linear(f, 16) → Tanh → Linear(16, 1) | une tête par itération, entraînée sur SON bootstrap stationnaire des mois (blocs géométriques de moyenne 6, `:248-256`) ; évaluation : médiane des 5 si ≥ 4 du même côté de la règle, sinon la règle | `:201-245` |

**Perte** (`:306-336`) : PPO à ratio coupé + 0,5·(V − cible)² − entropie·H (1e-3) + β·mean(μ²) (ancrage sur la
règle, continu seulement) + l2·Σ‖θ − θ₀‖² (vers l'initialisation). **Optimisation** (`:339-365`) : Adam lr 3e-4,
**LambdaLR** : lr × max(1 − it/iterations, 0,05) ; 300 itérations ; **γ = 0,3** (remplace 0,95), λ = 0,95 ;
2 époques, mini-lots 128 ; KL d'arrêt 0,015 ; clip 0,2.

**Variantes** (`entrainer_ppo_v2.py:31-41`, `BASE` = continu, β 1, l2 1e-3, entropie 1e-3, 2 époques, mini-lots
128, γ 0,3) :
| Variante | Ce qui la distingue | Paramètres |
|---|---|---|
| P1 ancre_norm | BASE, d = 32, observation 5 | 1 507 |
| P2 trois_niveaux | discret {0,7 ; 1 ; 1,3}, β = 0 | 1 572 |
| P4 bruite_perturbe | P1 + bruit N(0 ; 0,3) sur z et volatilité de la règle × exp(N(0 ; 0,2)) **à l'apprentissage seulement** | 1 507 |
| P3 cusum (sans RL) | m = m_règle × 0,5 tant que S > 4 (k = 0,5) ; S remis à 0 au début du bloc évalué | 0 |
| A rupture_residuel | d = 16, observation + CUSUM (8) | 595 |
| A+dd rupture_dd | A + récompense − 1,0 × max(0, aggravation du drawdown de la chaîne) (`ppo_v2.py:284-291`) — **terme de shaping** non déclaré en famille dans 05 | 595 |
| B chef_lineaire | `PolitiqueChef`, l2 = 1e-2, pas d'ancrage β | 75 (dont 18 pour l'acteur) |
| C ens_abstention | `PolitiqueEnsemble`, d = 16, CUSUM | 667 |

**Ensemble des graines à l'évaluation** (`ppo_v2.py:395-398`) : médiane des m des 10 graines si écart-type / médiane
≤ 0,15, sinon la règle.

**Protocole 8 blocs** (`entrainer_ppo_v2.py:72-100`) : bloc = décisions d'une année civile 2013 → 2020 (mois de
rendement d'entraînement : le bloc 2013 commence en 2013-06, le bloc 2020 ne garde que les décisions 2020-06 →
2020-11, soit 6-7 mois) ; exclus = bloc ± 3 mois (purge) ; apprentissage sur **tous les autres mois, passés ET
futurs** (validation croisée par blocs, pas un walk-forward) ; normalisation, σ_c et CUSUM sur ces mois ; 10 graines.
Les 10 PPO « finaux » sont ensuite entraînés sur tous les mois d'entraînement (`:123-127`).

### 3.6 PPO complet historique (`ig/politique.py`, `ig/ppo.py`) — non utilisé
Observation par nœud : X (398) + note/3 + σ + écart log(w/w_idx)/5 borné + taille dans l'indice + ctx et liquidités
diffusés à chaque nœud (`politique.py:26-42`) ; encodeur `EncodeurGraphe` d = 64 ; Δ_i = Linear(d, 1) (init 0) ;
gaussienne **censurée** sur [−2,3 ; 2,3] (masse des bornes dans log π ; Δ ≤ −Δ_max → poids 0) ; liquidités
c = c_max·σ(z) ; critique sur moyenne des plongements + contexte (`:51-125`) ; lr 3e-5, γ 0,95, 4 époques,
mini-lots 64, entropie 0 (`config.yaml:81-101`). C'est la seule implémentation conforme à DEC-59 (le RL fixe chaque
poids) ; les PPO réduit et v2 ne décident qu'**un ou deux scalaires par mois** **[ÉCART]** avec 04 §1.2 et 09 §9.2.

---

## 4. Règle fixe et mesures

### 4.1 Règle fixe « volatilite »
m = min(1, σ_c / max(vol_sp_1m(a), 1e-6)), c = 0, σ_c = **médiane** de vol_sp_1m sur les mois d'apprentissage du
pli (PPO réduit : `ppo_reduit.py:190-193, 210-213` ; v2 : `Norme.m_regle`, `ppo_v2.py:46, 88-91`). La règle ne fait
que **réduire** les paris du scoreur quand la volatilité réalisée sur 1 mois dépasse sa médiane (jamais au-dessus de
m = 1). En validation, σ_c est calculé sur tous les mois d'entraînement (`valider_2021_2022.py`, `Norme(p, ent)`).

### 4.2 Formules des mesures
| Mesure | Formule | Où |
|---|---|---|
| r mensuel (PPO, règle, scoreur seul, indice) | log-excédent net : log(tot) − log(1 + bench) | `env.py:67` |
| Excédent/an (PPO, validation) | expm1(12 · mean(r)) | `entrainer_ppo_v2.py:49-55`, `valider_2021_2022.py:59-69` |
| Excédent/an (scoreur, ablation, tableau final) | 12 · mean(e), e arithmétique contre le réplicat renormalisé | `ablation_sources.py:218`, `tableau_final.py:49-50` |
| IR | mean(r)/(std(r) + 1e-12) · √12 (std numpy, ddof 0) | `entrainer_ppo_v2.py:44-46`, `valider_2021_2022.py:54-56` |
| Perte max relative | expm1(min(cumsum r − cummax(cumsum r))) (en log puis expm1 en validation ; en log brut dans les blocs) | `valider_2021_2022.py:65`, `entrainer_ppo_v2.py:55` |
| Sans les 3 meilleurs mois | r trié, 3 plus grands retirés, expm1(12 · mean du reste) | `valider_2021_2022.py:62-64` |
| Excédent d'une année | expm1(Σ r sur les 12 mois) | `valider_2021_2022.py:66` |
| Blocs gagnés x/8 | nombre de blocs où IR_méthode − IR_règle > 0 **et** IR_méthode − IR_scoreur > 0 ; « méthode » = graine médiane (médiane des IR des 10 graines), ensemble, ou CUSUM | `entrainer_ppo_v2.py:104-111` |
| IC80 | 2 000 rééchantillonnages bootstrap (avec remise) des écarts d'IR par bloc à la règle ; borne basse = 10e centile ; « retenu » si blocs gagnés ≥ ⌈0,625·n⌉, écart moyen > 0 et 10e centile > 0 ; version stricte 6/8 avec le 5e centile | `entrainer_ppo_v2.py:106-119` |
Le PPO réduit utilise `resume` (`entrainer_ppo_reduit.py:43-49`) : mêmes formules + frais/an = 12·mean(frais).

**Deux références différentes** : le scoreur est mesuré contre le **réplicat** (w_idx·r, ablation, tableau final,
évaluation walk-forward), le PPO et la règle contre **^SP500TR** (env). L'écart réplicat/indice entre dans les
seconds, pas dans les premiers. **[ÉCART]** avec 06 §2.2 : ni DSR ni PBO ne sont calculés dans le code (aucune
occurrence) ; le comparateur « scoreur seul top 20-30 à parts égales » (`mesure.top_k`, `config.yaml:104`) n'est
utilisé nulle part.

---

## 5. Schéma du flux complet

```
SOURCES (Yahoo/Tiingo/FNSPID/Kaggle, SEC XBRL+Notes+8-K+3/4/5, CRSP-BCS, 13F, OSAP, TNIC/VTNIC, KPSS, FRED/ALFRED,
         French, JKP/AQR, Y-9C/Call, USAspending, FNSPID, GPR, WEO)
   │  point-in-time : dépôt < d_a ; 13F +45 j ; TNIC 1er juillet y+1 ; macro au millésime
   ▼
PANNEAU mensuel (ig/donnees/panneau.py::construire)
   univers dispo[a,i]  ─ cap_classe × flottant ─►  w_idx[a,i] (réplicat)        ret[a,i] (ouv.→ouv.)  bench[a]  cash[a]
   X[a,i,398] (rangs −0,5..0,5, NaN→0, drapeaux)   spread[a,i] (2-10 pb)        ctx[a,47] (marché, macro, régimes)
   groupes[a,i,3]  voisins/poids[a,i,12,30] (rangs ]0,1])  attr[a,i,12,30,5]  annexes Z_t[a,K_t,f], W_t[a,i,K_t] × 7
   │
   ▼
SCOREUR (ig/scoreur.py) — walk-forward mensuel, fenêtre 36→60 mois, 30 graines, gel 2020-12
   x ─MLP(F→d→d)─► h ─[GNN: h + MLP(concat h, msg groupes, msg relations×porte, msg annexes, présences)]─►
     ─[attention 1 tête entre titres du mois + FFN, pré-LN, résiduels]─► tête Linear(d,1) (+α·Linear(F,1)) ─► s=3·tanh(·/3)
   perte : −IR( w·r − w_idx·r − Σ|Δw|·spread ),  w = softmax(log w_idx + s)       (AdamW, lot plein)
   │  z-score en coupe par graine ► moyenne = note[a,i] ; σ[a,i] = dispersion entre graines
   ▼
GÉRANT (une décision scalaire par mois)
   règle fixe : m = min(1, σ_c / vol_sp_1m)            PPO v2 : m = m_règle × f_θ(z(vol, vix, Δvix, dispersion), σ̄, CUSUM)
   PPO réduit : m ∈ [m_min, m_max], c ∈ [0, c_max] = g_θ(ctx brut, c, σ̄)
   │
   ▼
POIDS : w_i = (1 − c) · softmax_i( log w_idx,i + m · note_i )   (dispo seulement)
   │
   ▼
EXÉCUTEUR (ig/env.py) : ordre ≥ 10 €, frais = Σ|Δw|·spread, tenue ouverture e_a → e_{a+1}, dérive des poids
   r_a = log(Σ w(1+ret) + (c − frais)(1+cash)) − log(1 + bench_a)   ──►  récompense PPO (×100, frères S1, GAE γ, λ 0,95)
                                                                     ──►  mesures : excédent/an, IR, perte max, blocs x/8, IC80
```

---

## 6. Choix de conception discutables ou fragiles — questions pour l'état de l'art

Classés par gravité estimée (impact possible × fragilité). Chaque ligne : le choix (code), pourquoi il est fragile,
la question précise à poser à la littérature.

| # | Choix (code) | Fragilité | Question pour l'état de l'art |
|---|---|---|---|
| 1 | **Perte = IR sur la fenêtre** (`perte_ir`, `scoreur.py:91-105`) : un seul scalaire par fenêtre de 36-60 mois, lot plein, 22 k-57 k paramètres, AdamW 0,1, 15 époques par mois en démarrage à chaud | ~60 observations effectives pour l'objectif ; l'IR d'échantillon est très bruité (erreur type ≈ 0,3 sur 85 mois) ; sur-apprentissage du ratio ; le démarrage à chaud accumule l'historique de manière non contrôlée | Pour un apprentissage de bout en bout « portefeuille → Sharpe/IR », quelle taille d'échantillon, quelle régularisation et quel objectif de substitution (MSE / SDF d'AIPM, rang, utilité moyenne-variance, Sharpe différentiel) donnent la meilleure généralisation hors échantillon sur des données mensuelles de ~500 actions ? |
| 2 | **Combinaison des graines par z-score puis moyenne** (`agreger`, `scoreur.py:362-375`) | l'amplitude apprise (calibrée sur les frais) est jetée ; l'échelle effective dépend du nombre de graines et de leur désaccord ; m = 1 n'a pas de sens économique fixe ; l'ablation par graine mesurait des notes brutes | Comment combiner un ensemble de modèles de score pour un portefeuille à budget de risque actif (moyenne des notes brutes, des poids, des z-scores, calibrage de l'échelle par l'erreur de suivi visée) ? Quelle règle de taille de pari (Grinold-Kahn, « alpha = IC × vol × score ») ? |
| 3 | **Validation croisée par blocs pour le PPO v2** (`entrainer_ppo_v2.py:75-89`) : apprend sur les années futures, purge 3 mois, blocs de 6-12 mois, IR par bloc sur 6-12 points ; IC80 bootstrap sur 8 écarts | fuite de régime (le PPO « connaît » le calme de 2017-2019 en évaluant 2015) ; IR à 12 points très bruité ; 8 valeurs bootstrap ne donnent pas un intervalle fiable ; nombreuses variantes testées (≥ 7 × 3) | Pour une politique de timing mensuelle sur < 100 mois, quel protocole d'évaluation (walk-forward ancré, CPCV de López de Prado avec purge/embargo, PBO, DSR) et quel nombre minimal de mois faut-il pour distinguer un gain d'IR de 0,01-0,1 du hasard ? |
| 4 | **Gérant scalaire** : le RL ne décide que m (et c) (`ppo_reduit.py:41-47`, `ppo_v2.py`), observation de 4-8 variables de volatilité ; γ = 0,3 | écart à DEC-59 (le RL ne fixe aucun poids par titre) ; avec une seule décision mensuelle et une récompense très bruitée, le RL est un problème de timing de volatilité à faible signal ; γ = 0,3 = quasi myope (contraire à 05 §1) | Le RL apporte-t-il quelque chose au-delà d'une règle de ciblage de volatilité ou d'un modèle de régime (HMM, Kalman) pour moduler l'agressivité d'un portefeuille actif ? Quelles preuves hors échantillon existent pour le « volatility-managed » appliqué au risque ACTIF (et non au marché) (Moreira-Muir, Cederburg et al. 2020) ? |
| 5 | **Réplicat d'indice maison** w_idx = cap_classe × flottant estimé, flottant borné [0,3 ; 1], inconnu → 1 (`panneau.py:891-932`) ; correction du 11/12 non commitée et non encore propagée aux notes | la cible de la perte et le portefeuille neutre dépendent de ce réplicat ; une erreur systématique (mégacaps, fondateurs, classes) crée un pari involontaire contre l'indice ; scoreur mesuré contre le réplicat, PPO contre ^SP500TR | Quelle erreur de suivi typique entre une pondération reconstruite (capitalisation × flottant publié SEC) et les poids S&P réels ? Existe-t-il une méthode publique de reconstruction de l'IWF S&P à partir des 10-K/13F, et faut-il entraîner contre le réplicat ou contre l'indice réel ? |
| 6 | **Portefeuille multiplicatif** w ∝ w_idx · e^{m·s}, sans plafond, sans budget de part active (`scoreur.py:86-88`) | les petits poids bougent peu, les mégacaps beaucoup ; le risque actif dépend de la concentration de l'indice ; aucune contrainte de neutralité bêta/taille (biais taille/bêta possibles, plan/11 H1) | Quelle construction de portefeuille « enhanced indexing » (softmax autour de l'indice, optimisation avec erreur de suivi cible, neutralisation bêta/taille/secteur, bandes de non-transaction) est la plus robuste pour un signal d'IC ≈ 0,01 ? |
| 7 | **Graphe agrégé par moyennes** : 22 messages moyens concaténés dans un MLP, poids = rangs ]0, 1], 1 saut, pas d'attention par relation, liens négatifs supprimés (`reseau.py:35-70, 135-151`, `panneau.py:1698-1716`) | le signe et la force relative des effets entre types sont mal représentés ; 22 canaux × 32 dimensions pour ~60 mois → sur-paramétrage (G : 57 k paramètres) ; sur un marché sans vente à découvert les graphes se valent (DeepTrader) | Quelle architecture de GNN hétérogène (R-GCN avec base partagée, HGT, attention par relation, propagation de rendements des voisins en caractéristique simple) généralise le mieux pour la prédiction mensuelle en coupe de grandes capitalisations, et l'apport du graphe dépasse-t-il les colonnes « rendement moyen des voisins » ? |
| 8 | **Rangs en coupe avec NaN → rang médian** pour 398 colonnes (`panneau.py:71-79`) | une donnée absente est confondue avec une valeur médiane (drapeaux par famille seulement) ; 398 entrées pour ~500 titres × 60 mois ; colonnes retirées laissées comme constantes | Pour des réseaux sur caractéristiques de type JKP/OSAP, quelle imputation (médiane, 0 + masque par colonne, imputation apprise, Freyberger et al. 2025) et quelle réduction de dimension (IPCA, sélection, ridge) donnent les meilleurs résultats hors échantillon ? |
| 9 | **Le scoreur ne voit aucun contexte macro** (`reseau.py:20-32`), sauf via les nœuds annexes (variante GNN) | aucune interaction caractéristique × régime dans L et S ; le PPO doit compenser avec une seule variable m | Les modèles de rendement en coupe gagnent-ils à interagir les caractéristiques avec des variables macro (Gu-Kelly-Xiu 2020 : 8 macro × 94 caractéristiques) ou à conditionner l'attention par le régime ? |
| 10 | **Univers et rendements** : nœud seulement si clôture d_a ET ouverture e_a existent (`panneau.py:381`) ; radiation : dernière clôture puis 0, sans rendement de radiation (`:958-963`) ; mesures du scoreur sur `dispo & ret fini` (`ablation_sources.py:142`) | légère information future dans l'univers (titre coté le lendemain) ; biais de radiation (faillites, rachats) ; membres sans cours exclus (survivant résiduel) | Quelle est l'ampleur typique du biais lié aux rendements de radiation omis (Shumway 1997) et au survivant résiduel pour un univers S&P 500 2010-2020, et comment l'encadrer sans CRSP ? |
| 11 | **Fenêtre du scoreur sans embargo** : le mois b = a − 1 entre dans l'entraînement de la décision a ; son rendement court jusqu'à l'ouverture e_a, postérieure à la décision (`scoreur.py:193-197`, `panneau.py:955-957`) | fuite d'une nuit (clôture d_a → ouverture e_a) sur la dernière étiquette ; probablement négligeable mais non nulle | Quelle purge / quel embargo recommande la littérature (López de Prado) quand l'étiquette chevauche l'instant de décision d'une séance ? |
| 12 | **Coûts** : spread 2-10 pb linéaire en rang de taille, aucun impact, rotation cible-à-cible dans la perte mais avec dérive dans l'exécuteur (`panneau.py:2096-2101`, `scoreur.py:95-98`, `env.py:43-61`) | coûts optimistes pour une rotation de ~27 %/mois (plan/11) ; perte et mesure n'ont pas la même rotation | Quels coûts de transaction réalistes (spread effectif + impact) pour des membres du S&P 500 rééquilibrés mensuellement à cette taille de capital, et faut-il pénaliser la rotation avec dérive dans la perte ? |
| 13 | **Signaux OSAP alignés sur le mois de décision** (`t.loc[m]`, `panneau.py:1768-1778`) et utilisés dès 2010 | le décalage de publication de chaque signal OSAP (convention `yyyymm`) n'est pas vérifié signal par signal ; certains signaux ont été publiés après 2010 (AIPM Table 11 : n'utiliser un signal qu'après sa date de publication académique) | Quelle est la convention exacte de datation des « Predictors » OSAP (signal à yyyymm utilisable pour le rendement de yyyymm + 1 ?) et quel est l'effet de l'usage pré-publication des anomalies (McLean-Pontiff 2016 : −58 % après publication) ? |
| 14 | **Secteur de repli = SIC actuel** (`panneau.py:1111-1116`) ; TNIC/VTNIC prolongés par la dernière année publiée (`:1205`) | légère anticipation (classification actuelle) ; arêtes figées à la fin de la source | Ampleur du biais d'anticipation lié à une classification sectorielle actuelle appliquée au passé (Kahle-Walkling 1996) ? |
| 15 | **Normalisation et règle du PPO v2 calculées sur des mois futurs** dans le protocole par blocs (`ppo_v2.py:344-345`, `entrainer_ppo_v2.py:80-81`) | σ_c (médiane de volatilité) et la standardisation intègrent les années postérieures au bloc ; la règle fixe elle-même n'est pas causale dans les blocs | Dans une évaluation de timing, faut-il calibrer les seuils de la règle de référence uniquement sur le passé (expanding window) pour une comparaison juste ? |
| 16 | **B chef_lineaire : apprentissage par actions tirées, évaluation par l'espérance du mélange** (`ppo_v2.py:192-198, 370-377`) ; A+dd : terme de drawdown non déclaré en famille de shaping (05 §1.1) | la politique évaluée n'est pas la politique apprise ; le shaping de drawdown change l'optimum | Pour une politique catégorielle à mélange d'experts, l'évaluation par espérance est-elle cohérente avec l'objectif PPO ? Quelle littérature sur les pénalités de drawdown en RL de portefeuille (CVaR, récompenses sensibles au risque) ? |

**Les 8 plus fragiles** (pour la recherche qui suit) : 1, 2, 3, 4, 5, 6, 7, 8.

---

## 7. Récapitulatif des écarts plan → code

| Plan | Ce que dit le plan | Ce que fait le code |
|---|---|---|
| 04 §1.1, 09 §9.1 | GNN relationnel à **attention par type d'arête**, attributs d'arête, poids signés, 2 sauts pour certains liens ; attention libre d_f = 256 ; 10 graines ; caractéristiques JKP après leur date de publication | moyennes par type + MLP de fusion, portes d'attributs, poids = rangs > 0, 1 saut ; attention 1 tête d = 32 ; 30 graines ; pas de filtre de date de publication des anomalies |
| 04 §1.1 | le scoreur voit les nœuds facteurs économiques | `ctx` jamais lu par le scoreur ; facteurs seulement en nœuds annexes (variante GNN) |
| 04 §1.2, DEC-59, 09 §9.2 | le RL fixe le poids de chaque entreprise (Δ_i), Dirichlet ou gaussienne sur Δ, observation riche (notes, σ, outils, portefeuille) | PPO réduit / v2 : 1-2 scalaires (m, c) à partir de 4-49 variables de contexte ; l'implémentation Δ_i (`politique.py`) existe mais n'est pas utilisée |
| 05 §1 | ne pas être myope ; récompense simple log-excédent net | γ = 0,3 en v2 ; A+dd ajoute une pénalité de drawdown |
| 05 §1.2, 09 §9.1 | objectif du scoreur : Sharpe du portefeuille long seul après frais | IR de l'écart au **réplicat** après spread × rotation (sans dérive) |
| 06 §2.2 | DSR et PBO obligatoires pour lire la validation ; registre des essais | non implémentés ; critères écrits avant, IC80 bootstrap sur 8 blocs |
| 06 §4.1 | comparateur « 20-30 meilleures notes à parts égales » | `mesure.top_k` non utilisé |
| 00 §6.1, DEC-55 | contraintes (nombre minimal de titres, liquidités) choisies sur la validation | aucune contrainte de nombre de titres ; c = 0 en v2 |
| `panneau.py:891-892` (commentaire) | flottant borné à [5 %, 100 %] | borné à [0,3 ; 1,0] (`:920`) |
| `config.yaml:27` | `outils.secteur: sic2` | non lu par `panneau.py` (secteurs FF49 datés, DEC-67) |
