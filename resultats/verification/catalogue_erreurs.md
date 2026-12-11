# Catalogue des erreurs d'invest_graphe — mémoire collective des agents

Lu AVANT d'agir par relecteur-code, generaliseur-erreur, verificateur-echantillon, auditeur-panneau.
Complété APRÈS chaque correction (skill cycle-correction, étape 6) : une ligne par MOTIF, pas par cas.
Format : `motif | exemple réel | où c'est corrigé | contrôle qui l'attrape désormais`.

## Valeurs non finies et calcul
| Motif | Exemple réel | Correction | Contrôle |
|---|---|---|---|
| Somme de `pd.Series` d'index différents → NaN au lieu de 0 | W_etat : 25 476 NaN, scoreur et PPO NaN dès le 1er pas (30/11/2026) | `ig/donnees/noeuds_annexes.py:etat` (concat + groupby sum) | barrière n° 13 (entrées finies), n° 14 (notes du banc d'essai) |
| Citation NaN (float) passée à `re` | `filiale_du_groupe` aurait planté la reconstruction (30/11) | `isinstance(citation, str)` | test `tests/test_liens_d2.py` |

## Mauvaise entité
| Motif | Exemple réel | Correction | Contrôle |
|---|---|---|---|
| CIK erroné pour un symbole (homonyme, filiale, trust) | DD-201708 = DuPont Fabros 67 mois ; WB, EP, BGG, CPGX, MDR, STR, MDP (29-30/11) | `donnees/brut/sp500/cik_manuels.csv` | barrière n° 2 (DuPont 2014) ; relecture C |
| CIK manuel non transmis à l'extraction SEC | 21st Century Fox sans comptes ni capitalisation 156 mois (30/11) | `scripts/reconstruire_panneau.py:ciks` lit cik_manuels.csv | barrière n° 7 (Fox ≥ 40 mois) |
| Prédécesseur absent (fusion, scission) | BHGE → BKR, WRK, LLL, MYL, WBA, AGN, BG (29/11) | `donnees/brut/sp500/predecesseurs.csv` | barrières n° 3 et 6 |
| Symbole repris par une autre société | FOXA/FOX avant 2019 = 21st Century Fox (29/11) | `symboles_dates.csv` | barrière n° 7 |
| Homonyme à forme juridique étrangère | « Merck KGaA » rattaché à Merck & Co (D2, 30/11) | `fino1_clients_texte.py:homonyme_etranger` | test |
| Contrepartie = le déclarant lui-même (nom actuel ou ancien) | « Dun & Bradstreet » → Moody's ; 189 lignes de 8-K (D3 bis, 30/11) | `en_main.auto_mention` | test |
| Contrepartie filiale du déclarant ou l'inverse | Coterra/Cimarex, Vontier/Fortive, Intel/Altera (D3 bis) | `en_main.filiale_du_groupe` | test |
| Nom générique d'un seul mot | BRANDS, SQUARE, GRACE (D1, 29/11) | `fino1_clients_texte.py:table_noms`, `mot_seul_valide` | test D1 |
| Premier mot générique commun (UNITED, FIRST, GENERAL) pris pour un lien de groupe | relecteur-code (30/11) | `en_main.filiale_du_groupe` exige 2 mots | `tests/test_liens_d2.py::test_relecture_30nov` |
| Faux positif CONNU et ACCEPTÉ : auto_mention avec un nom d'un seul mot | « Apple » ⊂ « Apple Hospitality REIT » ; l'égalité stricte perdait 78 vraies auto-mentions sur 189 (TE Connectivity/Covidien ← Tyco, Scripps Networks ← E.W. Scripps, T-Mobile ← MetroPCS, RTX ← Raytheon, Zimmer Biomet ← Biomet, Honeywell, Travelers) ; aucun faux cas dans les données (30/11) | refusé après mesure | — |
| ENTITE : entité à PLUSIEURS CIK (ancien CIK + holding, predecesseurs.csv) remplie CIK par CIK (`out[:, i] = v`) : le dernier CIK écrase toute la colonne, NaN compris | BLK 0 mois d'effectifs au lieu de 156, DIS 38 au lieu de 121, CR, NE, BG (E22, 08/12) | `en_main._par_depot` réunit les dépôts de tous les CIK de l'entité ; `plus._serie_par_entite` délègue ; `inities` par groupe de CIK (doublons retirés) ; `age_wikidata` fondation la plus ancienne. Restent « dernier CIK gagne » sans NaN (similarité concurrents, fluidité, banques prêteuses : périodes disjointes) | tests/regression/test_par_depot_multi_cik.py, test_multi_cik_inities_age.py |
| ENTITE : 10-K COMBINÉ (société + filiales déclarantes) : une ligne SRAF par société déclarante rangée sous le CIK du dépôt ; la dernière ligne gagnait | Southern Company à Gulfport (Mississippi Power) et SIC 4924 (Southern Company Gas) ; Evergy à Topeka ; 981 dépôts / 29 sociétés au SIC changé (section C lot 4, 08/12) | `entetes.construire` garde le bloc `cd_central_index_key == CIK` | — |
| ENTITE : nom de société mère ACTUEL appliqué rétroactivement par USAspending (« RTX CORPORATION » dès 2007) puis alias vers le CIK actuel | UTC 2010-12 : 14,8 % de CA fédéral au lieu de ~0 (contrats de Raytheon Company) (section C lot 5, 09/12) | `noeuds_annexes.ALIAS_AVANT` : alias daté (avant 2020 T2 → Raytheon Co) | — |

## Lecture de texte (Fino1, règles)
| Motif | Exemple réel | Correction | Contrôle |
|---|---|---|---|
| Sens client / fournisseur inversé | « engine supplier to PACCAR » ; « suppliers, the largest of which, Pfizer » (D1, D2) | `fino1_clients_texte.py:sens` (grammaire) | test |
| Part d'un GROUPE de clients prise pour celle d'un seul | « collectively 20 % » (FICO), « respectively » (29/11) | `lire_fino1` : part NaN | relecture D2 |
| Part d'une sous-partie des revenus venant du client | MSCI → BlackRock 87 % (D2, 30/11) | `lire_fino1` : motif « of our revenues from X were attributable » | test |
| Partie mentionnée mais pas partie au contrat | ~moitié des contreparties 8-K (D3, 29/11) | Fino1 v3 « partie » + citation vérifiée | barrière n° 10 |
| Pseudo-segment pris pour une activité | « NonsegmentItems », « TotalSegments » (D4 bis, 30/11) | `en_main.PSEUDO_SEGMENT` | — |
| Secteur FF49 mal choisi par Fino1 | Newell Play → Rubber ; Ecolab Global Energy → Utilities (NON corrigé) | à faire : `regleur-fino1` | relecture D4 |
| Mot-clé le plus éloigné retenu | « suppliers … customers, the largest of which X » (relecteur-code, 30/11) | `fino1_clients_texte.sens` : mot-clé le plus proche ; 0 lien changé en données réelles | relecture |

## Comptes SEC
| Motif | Exemple réel | Correction | Contrôle |
|---|---|---|---|
| Concept de CA partiel préféré au total | General Mills « Revenues » 2,19 au lieu de 18,1 Md$ (29/11) | `sec.py` : MAX_DU_DEPOT | barrière n° 4 et 5 |
| Annuel et 12 mois glissants incohérents | 173 cas (29/11) | `sec.py:series_cle` | barrière n° 5 |
| CA publié sous une balise propre à la société | MAA, T. Rowe (B32, corrigé sans téléchargement le 08-09/12, a8e63aa) | lecture sous les balises d'extension (Notes SEC) | — |
| SILENCIEUX : poste de bilan plus publié gardé indéfiniment (`connue_a` sans âge) puis additionné à des postes récents | HII 2020, CB 2014, JEF, ED, ORLY : dette courante de 2011 + dette longue récente, dette ×5 (section C lot 3, 08/12) | `panneau.py` : instants écartés si plus vieux que le dernier bilan de > 280 j (dct, stb) ou > 400 j (autres) | — |
| ECHELLE : part de classe CRSP reportée après une fusion ou une conversion de classes | WBD 2022-08 → 2023-05 (cap 0,21 × entreprise), ZTS 2013, ES, OKE, LUMN (section C lot 1-2) | report coupé si les actions de l'entreprise varient de > 30 % depuis la dernière mesure CRSP | tests/regression/test_cap_classe_structure.py |
| Membre géographique résiduel (RestOfWorld) pris pour « hors USA » ; sous-totaux Total* additionnés | Edwards 2020 0,14 au lieu de 0,43 ; Newell 0,66 au lieu de 0,30 ; 1 324 membres-mois, 32 entités | `plus.notes` : HORS_US = totaux seulement, Total* englobants exclus | — |
| SILENCIEUX : trimestre direct publié tardivement (comparatif du dépôt suivant) prioritaire sur le trimestre dérivé (annuel − 9 mois) publié à temps | CA 12 mois bloqué 2 à 4 trimestres : 9 386 nœuds, 616 sociétés (section C lot 3 : COST, AZO, LUV…) | `sec._trimestres` garde la version publiée le plus tôt ; retard > 80 j : 2 918 → 1 220 sur 250 sociétés | tests/regression/test_t4_derive_plus_tot.py |
| ECHELLE : valeur pays extrême (hyperinflation) dans une moyenne régionale pondérée | Amériques hors USA 2018 : inflation 210 (21 020 %, Venezuela) | `noeuds_annexes._weo_regions.moy` : pays plafonnés (inflation [−10, 50] %, croissance [−30, 30] %) | — |

## Chaîne et exploitation
| Motif | Exemple réel | Correction | Contrôle |
|---|---|---|---|
| Échec silencieux d'une étape de chaîne (marqueur « fini » écrit quand même) | export du graphe sans argument, banc d'essai NaN, PDF sans JSON (30/11) | `scripts/nuit_suite.sh` | `scripts/verifier_journaux.sh`, barrière n° 14 |
| Forme d'un tableau changée (voisins [M,N,k] → [M,N,12 relations,k], secteur [M,N] → [M,N,3]) sans adapter tous les lecteurs | page du banc d'essai : `exporter_verification.py` plantait (30/11) ; exporter_graphe et exporter_explorateur déjà adaptés | relation 0 = corrélation, groupe 0 = FF49 (panneau_meta.json) | `verifier_journaux.sh` |
| Fichier nécessaire laissé dans le bloc-notes (effacé au redémarrage) | stats du PDF (30/11) | `scripts/stats_donnees_manquantes.py` | — |
| Saturation mémoire par tâches lourdes en parallèle | deux chaînes Fino1 + reconstruction (29/11) | une tâche lourde à la fois | agent surveillant-ressources |
| Disque externe T7 déconnecté en pleine extraction | 2 fois (29/11) | reprise depuis 2024q3 ; caffeinate | agent surveillant-ressources |
| Fenêtre de trimestres supposée contiguë | relecteur-code (30/11) | `noeuds_annexes.etat` exige 8 trimestres contigus | — |
| Copie float32 entière d'une grosse matrice pour un contrôle | relecteur-code (30/11) | `controles_apres_reconstruction.non_finis` par tranches | — |
| Archive zip ouverte en ajout (« a ») pendant un long téléchargement : une coupure efface l'index central, l'archive entière devient illisible | relecteur-code (08/12), confirmé sur 2003q1.zip | lots de 500 écrits en .part puis renommés (`scripts/telecharger_form4_brut.py`) ; aucun autre ZipFile(…, "a") dans ig/ ni scripts/ | relecteur-code |
| Raccord de deux séries de cours par la MÉDIANE du rapport sur tous les jours communs (ajustements de dividendes différents → saut au raccord) | STI 2017-11-13 +10,4 % au lieu de +0,95 % (ancien −4,1 %), CHK, CA (08/12) | `cours_kaggle.assembler` : rapport au jour commun le plus proche ; aucun autre raccord dans ig/ ni scripts/ (generaliseur-erreur) | tests/regression/test_raccord_assembler.py |
| Cours ajusté d'une source tierce faux les jours de distribution exceptionnelle (scission, dividende spécial) | WIKI : CVC 2011-07-01 +40 % au lieu de +1,7 %, HOT 2006-04-10 +23 % au lieu de −0,6 % ; 13 jours (08/12) | `cours_kaggle.corriger_ajustement_wiki` : rendement recalculé (cours + dividende) les jours de dividende sans split en écart > 2 % | tests/regression/test_ajustement_wiki.py |
| Rapprochement CUSIP par nom VOISIN (autre société ou obligation) pris pour une preuve contre une série | GGP → Simon Property, PARA → Paramount Gold, PX → Linde AG, AABA → obligation Yahoo (08/12) | `controle_tiingo_13f.py` : signalement seulement, CUSIP d'actions seulement ; ailleurs le CUSIP ne sert qu'à CONFIRMER (un faux rapprochement échoue sans effet) | — |
| SILENCIEUX : deux postes d'un même calcul tirés de bilans de dates différentes | PNC 2018 pertes latentes 0,195 au lieu de −0,027 (juste valeur HTM de 2013) | `panneau.py` : htm et htm_jv écartés si leurs fins diffèrent de > 45 j | — |
| SILENCIEUX : ratio dont les deux termes datent de moments où le nombre d'actions diffère (flottant 10-K de fin T2 / capitalisation du jour) | FIS, GPN, RTX, TFC après fusion : flottant 0,52-0,57 au lieu de ≈ 1 pendant 15 mois ; réplicat S&P sous-pondéré (contrôle Vanguard N-PORT, 11/12) | `panneau.py` : flottant / capitalisation AU JOUR DU FLOTTANT (actions bilan ± 45 j), borné [0,2 ; 1,3] sinon ancien rapport | tests/regression/test_flottant_meme_date.py |
| Nom d'une entité pris chez le détenteur ACTUEL d'un symbole repris par une autre société, puis CUSIP rapprochés par ce nom | S → SentinelOne (Sprint), STI → Solidion (SunTrust), APC → ARKO (Anadarko), BBT → Berkshire Hills/Beacon (BB&T), LB → LandBridge, ABX → Abacus (Barrick) ; défauts de livraison et positions 13F d'une autre société (09/12) | `exporter_explorateur.noms_societes` : nom actuel gardé seulement si son CIK = CIK de l'entité ; `actuels_verifies` | relecteur-code |
| CUSIP de FONDS déclarés sous le nom de la société de gestion, rapprochés par le nom | 10 ETF et fonds Franklin/Templeton sous BEN, fonds First Trust sous FMY (09/12, generaliseur-erreur) | `treize_f.table_cusip` : nom principal de fonds refusé, nom principal d'une autre société refusé, émetteur vérifié quand le nom diffère ; homonymes renommés (LB/BBWI, BBT/TFC) départagés par le symbole coté par la même société | relecteur-code |
| Optimisation changeant le TYPE d'un objet (DataFrame → sec.ParCle) sans adapter tous ses lecteurs ; validée par comparaison de UNE fonction (series_cle) et les tests unitaires, jamais par une reconstruction | trimestre_yoy et 3 filtres de panneau.py plantent à la reconstruction du 09/12 (TypeError unhashable DataFrame) | tous les filtres par clé passent par `sec._sel` (DataFrame ou ParCle) ; 60/60 sociétés identiques | test d'équivalence ParCle ; toute optimisation de la reconstruction passe par une reconstruction complète avant commit |
| Identifiants de groupe attribués dans l'ORDRE DE PARCOURS (setdefault sur un dictionnaire) : reconstruction non reproductible à l'octet | ville et zone métro du siège renumérotées entre deux reconstructions du 09/12 (bijection, même contenu) — auditeur-panneau | `panneau.py` : numéros réattribués dans l'ordre alphabétique des noms | auditeur-panneau |
| Tâche lourde AJOUTÉE sur une machine déjà chargée sans vérifier la mémoire : processus tué (OOM), tout le pool tombe (BrokenProcessPool) | cloud 10/12 : 5 processus GNN (~5,4 Go chacun ≈ 27 Go / 30) + 3 processus ajoutés → GNN arrêté à 5 graines sur 30 | reprise sans refaire (ABLATION_GRAINE_DEBUT) ; GNN sur 4 processus ; vérifier `free -g` et le RSS par processus AVANT tout ajout | — |
| File d'attente « attendre que X soit fini » écrite avec `pgrep -f <motif>` dans une commande qui contient elle-même le motif (sh -c "… pgrep -f motif …") : elle se reconnaît, ou se déclenche trop tôt selon l'échappement | cloud 10/12 : variantes PPO « libres » lancées pendant 9 autres → mémoire 30/30 Go, swap 13/16 | arrêt des 6 lancements prématurés ; file d'attente dans un SCRIPT à part, motif ancré sur le processus Python (`^.venv/bin/python …`) | — |
| Arrêt (kill) du processus parent d'un ProcessPoolExecutor : les processus fils (spawn_main, resource_tracker) restent orphelins (ppid 1), continuent à calculer (~1 Go chacun) et peuvent écrire des sorties | banc d'essai et ablation arrêtés le 11/12 : 6 orphelins trouvés | après tout kill : `ps -o pid,ppid,command` sur les spawn_main, arrêter ceux de la tâche | — |
| File d'attente « attendre le PID X » avec un PID vide (pgrep sans résultat) : `kill -0` échoue tout de suite, la tâche lourde démarre en même temps que l'autre | 11/12 : ablation lancée pendant les témoins | vérifier que le PID n'est pas vide (`test -n`) avant d'armer la file | — |
| LightGBM et torch dans le même processus : deux libomp incompatibles (OMP Error #15) | témoins du 11/12 | module sans torch (ig/fenetres.py) et un processus par témoin ; jamais KMP_DUPLICATE_LIB_OK (résultats faux possibles) | — |

