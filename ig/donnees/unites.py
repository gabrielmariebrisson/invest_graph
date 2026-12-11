"""Unité, format d'affichage et définition de chaque attribut du panneau (pour l'explorateur et les contrôles).

Formats : pct (fraction affichée en %), pp (écart en points de %), x (multiple), nb (nombre), jours, usd_log (log
d'un montant en $ → $), usd_log1p (log(1 + montant en $)), compte_log1p (log(1 + nombre)), presence (drapeau),
osap (valeur brute du signal académique, unité propre à l'article).
"""

U = {
    # T-02 signaux de prix
    "mom_1": ("pct", "Rendement sur 1 mois (21 séances)"),
    "mom_3": ("pct", "Rendement sur 3 mois (63 séances)"),
    "mom_6_1": ("pct", "Rendement de −6 à −1 mois (dernier mois exclu)"),
    "mom_12_1": ("pct", "Rendement de −12 à −1 mois (dernier mois exclu)"),
    "vol_1m": ("pct", "Volatilité quotidienne sur 1 mois (écart-type des rendements log quotidiens)"),
    "vol_12m": ("pct", "Volatilité quotidienne sur 12 mois"),
    "beta_12m": ("nb", "Bêta au S&P 500 sur 12 mois (rendements quotidiens)"),
    "idio_12m": ("pct", "Volatilité quotidienne propre (hors marché) sur 12 mois"),
    "max_1m": ("pct", "Plus forte hausse quotidienne du mois"),
    "skew_12m": ("nb", "Asymétrie des rendements quotidiens sur 12 mois"),
    "haut_52s": ("pct", "Cours / plus haut des 52 semaines"),
    "liquidite": ("usd_log1p", "Volume moyen échangé par jour en $ (63 séances)"),
    # T-13 / T-07 valorisation
    "taille": ("usd_log", "Capitalisation boursière"),
    "bm": ("x", "Fonds propres / capitalisation"),
    "ep": ("pct", "Résultat net 12 mois / capitalisation"),
    "sp": ("x", "Chiffre d'affaires 12 mois / capitalisation"),
    "cfp": ("pct", "Flux de trésorerie d'exploitation 12 mois / capitalisation"),
    "ebitda_ev": ("pct", "EBITDA 12 mois / valeur d'entreprise"),
    "ebit_ev": ("pct", "Résultat opérationnel 12 mois / valeur d'entreprise"),
    "fcf_ev": ("pct", "Flux de trésorerie disponible (après rémunération en actions) / valeur d'entreprise"),
    "fcf_ev_avant_sbc": ("pct", "Flux de trésorerie disponible avant rémunération en actions / valeur d'entreprise"),
    # T-08 dette
    "dette_nette_ebitda": ("x", "Dette nette / EBITDA (manquant si EBITDA ≤ 0 : voir le drapeau ebitda_negatif)"),
    "ebitda_negatif": ("presence", "EBITDA sur 12 mois négatif ou nul"),
    "dette_nette_actifs": ("pct", "Dette nette / actifs"),
    "couverture_interets": ("x", "Résultat opérationnel / charges d'intérêts"),
    "levier": ("pct", "Passif hors dettes de location / actifs (comparable avant et après la norme ASC 842 de 2019)"),
    # T-01 qualité, rentabilité, croissance
    "gp_actifs": ("pct", "Marge brute 12 mois / actifs"),
    "marge_op": ("pct", "Résultat opérationnel / chiffre d'affaires"),
    "roe": ("pct", "Résultat net / fonds propres"),
    "cfo_actifs": ("pct", "Flux de trésorerie d'exploitation / actifs"),
    "conversion_fcf": ("pct", "Flux de trésorerie disponible / EBITDA"),
    "accruals": ("pct", "(Résultat net − flux d'exploitation) / actifs"),
    "non_monetaire": ("pct", "|Résultat net − résultat opérationnel| / chiffre d'affaires (éléments non monétaires)"),
    "croissance_ca": ("pct", "Croissance du chiffre d'affaires sur un an"),
    "croissance_actifs": ("pct", "Croissance des actifs sur un an"),
    "emission_actions": ("pct", "Variation sur un an du nombre d'actions (implicite des capitalisations, splits exclus)"),
    "capex_actifs": ("pct", "Investissements / actifs"),
    # T-14 dynamique
    "acceleration_ca": ("pp", "Croissance du dernier trimestre − croissance du trimestre précédent (sur un an)"),
    "effet_ciseaux": ("pp", "Croissance des coûts − croissance du chiffre d'affaires"),
    # T-09 concurrence
    "marge_brute": ("pct", "Marge brute / chiffre d'affaires"),
    "stabilite_marge": ("pp", "Stabilité de la marge brute (écart-type sur les trimestres récents)"),
    "sga_ca": ("pct", "Frais commerciaux et administratifs / chiffre d'affaires"),
    "rd_ca": ("pct", "Recherche et développement / chiffre d'affaires"),
    "revenus_differes_ca": ("pct", "Revenus différés / chiffre d'affaires"),
    # ajouts du 13/11/2026 : comptes SEC
    "dette_a_refinancer_24m": ("pct", "Dette à rembourser dans les 24 mois / dette totale"),
    "credit_disponible_actifs": ("pct", "Lignes de crédit non utilisées / actifs"),
    "engagements_achat_ca": ("pct", "Engagements d'achat non inscrits au bilan / chiffre d'affaires"),
    "loyers_ca": ("pct", "Dettes de location / chiffre d'affaires"),
    "depreciations_actifs": ("pct", "Dépréciations sur 12 mois / actifs"),
    "restructuration_ca": ("pct", "Charges de restructuration sur 12 mois / chiffre d'affaires"),
    "carnet_ca": ("x", "Carnet de commandes (obligations de prestation restantes) / chiffre d'affaires annuel"),
    "goodwill_actifs": ("pct", "Goodwill / actifs"),
    "rachats_capitalisation": ("pct", "Rachats d'actions sur 12 mois / capitalisation"),
    "rendement_dividende": ("pct", "Dividendes versés sur 12 mois / capitalisation"),
    "publicite_ca": ("pct", "Dépenses de publicité / chiffre d'affaires"),
    "carburant_couts": ("pct", "Coût du carburant / coût des ventes"),
    "stocks_actifs": ("pct", "Stocks / actifs"),
    "depots_actifs": ("pct", "Dépôts de la clientèle / actifs (banques)"),
    "pertes_latentes_fonds_propres": ("pct", "Pertes latentes sur titres (disponibles à la vente et détenus "
                                              "jusqu'à l'échéance) / fonds propres (banques)"),
    # ajouts : 13F
    "part_institutionnelle": ("pct", "Part de la classe d'actions déclarée par les gérants 13F (dernier trimestre publié ; "
                                      "plafonnée à 100 %, Nagel 2005)"),
    "part_indicielle": ("pct", "Part du capital détenue par les gérants passifs : Vanguard, BlackRock, State Street et "
                                "les gérants dont la part active est < 30 % (déduits des 13F)"),
    "nb_detenteurs": ("compte_log1p", "Nombre de gérants 13F détenteurs"),
    "concentration_detenteurs": ("nb", "Concentration des détenteurs (Herfindahl, 0 à 1)"),
    "flux_institutionnels_3m": ("pp", "Variation de la part institutionnelle sur 3 mois"),
    # ajouts : 8-K (importance divisée par 2 chaque mois)
    "evt_resultats": ("nb", "8-K de résultats (item 2.02), importance ½ par mois"),
    "evt_contrat": ("nb", "8-K « accord important » (1.01)"),
    "evt_fin_contrat": ("nb", "8-K « fin d'un accord important » (1.02)"),
    "evt_acquisition_cession": ("nb", "8-K acquisition ou cession (2.01)"),
    "evt_dette": ("nb", "8-K nouvelle dette ou exigibilité anticipée (2.03, 2.04)"),
    "evt_depreciation_restructuration": ("nb", "8-K restructuration ou dépréciation (2.05, 2.06)"),
    "evt_dirigeants": ("nb", "8-K changement de dirigeants ou d'administrateurs (5.02)"),
    "evt_retraitement_auditeur": ("nb", "8-K retraitement des comptes ou changement d'auditeur (4.01, 4.02)"),
    "evt_alerte": ("nb", "8-K avis de radiation ou faillite (3.01, 1.03)"),
    "evt_communication": ("nb", "8-K communication, autres événements (7.01, 8.01)"),
    "evt_total": ("nb", "Tous les 8-K, importance ½ par mois"),
    "jours_depuis_resultats": ("jours", "Jours depuis la dernière publication de résultats (8-K 2.02)"),
    # ajouts : FINRA
    "vad_part_capital": ("pct", "Actions vendues à découvert / actions en circulation (FINRA, 2017+)"),
    "jours_couverture_vad": ("jours", "Jours de volume nécessaires pour racheter les ventes à découvert"),
    "part_volume_vad": ("pct", "Part du volume échangé vendue à découvert (21 séances, 2009+)"),
    # ajouts : brevets
    "brevets_12m": ("compte_log1p", "Brevets délivrés sur 12 mois (KPSS)"),
    "valeur_brevets_capitalisation": ("pct", "Valeur de marché des brevets délivrés sur 12 mois (KPSS) / capitalisation"),
    # ajouts : Notes SEC
    "concentration_clients": ("pct", "Part des ventes réalisée avec le plus gros client publié"),
    "part_ventes_etat": ("pct", "Part des ventes réalisée avec l'État"),
    "part_ca_hors_usa": ("pct", "Part du chiffre d'affaires hors des États-Unis"),
    "influence_clients": ("nb", "Influence dans le graphe fournisseur → client (PageRank, 1 = moyenne)"),
    **{"voisins_r1_" + r_: ("pct", "Rendement du dernier mois (21 séances jusqu'à la décision) moyen des entreprises liées "
                             "par « %s », pondéré par la force du lien" % r_)
       for r_ in ("clients", "fournisseurs", "tnic", "brevets", "co_mentions", "actionnaires_communs", "correlation")},
    "retournement_secteur_1m": ("pct", "Rendement du dernier mois moins la moyenne de son secteur FF49 (retournement "
                                       "résiduel, Da-Liu-Schaumburg 2014)"),
    "saisonnalite_meme_mois": ("pct", "Rendement moyen du même mois calendaire que le mois à venir sur les 10 années "
                                      "passées (≥ 3 ans ; Heston-Sadka 2008)"),
    **{"voisins_r12_" + r_: ("pct", "Momentum 12-1 mois moyen des entreprises liées par « %s », pondéré par la force du "
                              "lien" % r_) for r_ in ("clients", "fournisseurs", "tnic")},
    "banques_preteuses": ("compte_log1p", "Nombre de banques distinctes nommées comme prêteuses ou agents du crédit "
                                          "sur 15 mois (Notes SEC, membres ou non ; 8-K 1.01 et 2.03)"),
    # ajouts du 14/11/2026 : données en main (donnees/BASES_MANQUANTES.md)
    "score_lbo": ("pct", "Rendement annuel implicite d'un rachat à effet de levier au prix du jour (50 % de dette au "
                         "taux BAA + 2 pts remboursée par le FCF sur 5 ans, revente à la même valeur d'entreprise)"),
    "croissance_implicite": ("pct", "Croissance perpétuelle du FCF implicite dans la valeur d'entreprise (DCF inversé, "
                                    "taux = 10 ans + 5 pts)"),
    "roic": ("pct", "Rendement du capital investi : résultat opérationnel après impôt / (fonds propres + dette − "
                    "trésorerie)"),
    "bfr_ca": ("pct", "Besoin en fonds de roulement (créances + stocks − fournisseurs) / chiffre d'affaires"),
    "surprise_resultats": ("nb", "Surprise de résultats standardisée (SUE) : résultat du trimestre − même trimestre un "
                                 "an plus tôt, en écarts-types des 8 trimestres précédents"),
    "part_ca_europe": ("pct", "Part du chiffre d'affaires en Europe (ou EMEA)"),
    "part_ca_asie": ("pct", "Part du chiffre d'affaires en Asie-Pacifique"),
    "part_ca_ameriques_hors_usa": ("pct", "Part du chiffre d'affaires au Canada et en Amérique latine"),
    "part_dette_taux_variable": ("pct", "Part de la dette portant une marge sur un taux variable (instruments de dette "
                                        "des Notes SEC)"),
    "nb_segments": ("compte_log1p", "Nombre de segments d'activité publiés"),
    "concentration_segments": ("nb", "Concentration du CA entre segments (Herfindahl, 1 = un seul segment)"),
    "dispersion_marges_segments": ("pp", "Écart-type des marges opérationnelles des segments"),
    "couverture_change_ca": ("x", "Notionnel des dérivés de change / chiffre d'affaires"),
    "couverture_matieres_ca": ("x", "Notionnel des dérivés sur matières premières / chiffre d'affaires"),
    "couverture_taux_dette": ("x", "Notionnel des dérivés de taux / dette"),
    "rotation_detenteurs": ("pct", "Rotation trimestrielle moyenne des gérants 13F détenteurs (pondérée par la valeur "
                                   "détenue)"),
    "flux_detenteurs": ("pct", "Flux trimestriel moyen (argent entrant − sortant) des gérants 13F détenteurs"),
    "participations_membres": ("nb", "Nombre de participations (mise en équivalence) avec d'autres membres de l'indice, "
                                     "comme actionnaire ou comme société détenue"),
    "evt_operation_annoncee": ("nb", "Opération annoncée (fusion, rachat, offre publique, scission) dans un 8-K « accord "
                                     "important », comme acquéreur ou comme cible ; importance ½ par mois, 12 mois"),
    "evt_annonce_sortie_indice": ("nb", "Annonce de sortie du S&P 500 (communiqué S&P), importance ½ par mois"),
    "similarite_10k": ("nb", "Similarité cosinus du 10-K avec celui de l'année précédente (Lazy Prices ; faible = "
                             "rapport très modifié)"),
    "similarite_10k_risques": ("nb", "Même mesure sur la section 1A « facteurs de risque »"),
    "similarite_10k_gestion": ("nb", "Même mesure sur la section 7 « rapport de gestion »"),
    "variation_longueur_10k": ("nb", "Variation (log) de la longueur du 10-K sur un an"),
    "similarite_totale_concurrents": ("nb", "Somme des similarités TNIC avec les concurrents (faible = produit "
                                            "différencié)"),
    # ajouts du 28/11/2026 (DEC-82) : téléchargements gratuits
    "fluidite_produits": ("nb", "Fluidité du marché de produits : vitesse à laquelle les concurrents se rapprochent du "
                                "vocabulaire de l'entreprise (Hoberg, Phillips & Prabhala 2014 ; élevé = menace)"),
    "achats_inities_6m": ("pct", "Achats d'initiés sur le marché libre (formulaires 4, code P) déposés sur 6 mois / "
                                 "capitalisation"),
    "ventes_inities_6m": ("pct", "Ventes d'initiés sur le marché libre (code S) déposées sur 6 mois / capitalisation"),
    "acheteurs_inities_6m": ("nb", "Nombre d'administrateurs ou dirigeants distincts ayant acheté sur 6 mois"),
    "avantage_marque": ("nb", "Section 1 du 10-K : mots de marque et de réputation pour 1 000 mots"),
    "avantage_brevets": ("nb", "Section 1 du 10-K : mots de brevets et de propriété intellectuelle pour 1 000 mots"),
    "avantage_reseau": ("nb", "Section 1 du 10-K : mots d'effet de réseau et de plateforme pour 1 000 mots"),
    "avantage_cout": ("nb", "Section 1 du 10-K : mots d'échelle et d'avantage de coût pour 1 000 mots"),
    "avantage_reglementaire": ("nb", "Section 1 du 10-K : mots de franchise, licence, exclusivité pour 1 000 mots"),
    "client_etat": ("nb", "Section 1 du 10-K : mentions de l'État, de la défense, du fédéral pour 1 000 mots"),
    "beta_ventes_pib": ("nb", "Bêta de la croissance sur un an du CA trimestriel sur celle du PIB réel (20 trimestres, "
                              "PIB au millésime connu)"),
    "contrats_federaux_ca": ("pct", "Contrats fédéraux des 12 derniers mois visibles (USAspending, société mère à "
                                    "l'action, retard 3 mois) / CA annuel"),
    "bm_tnic": ("nb", "book-to-market − médiane des concurrents TNIC du mois (valeur relative, ≥ 3 pairs)"),
    "ep_tnic": ("nb", "rendement des bénéfices − médiane des concurrents TNIC"),
    "sp_tnic": ("nb", "ventes / capitalisation − médiane des concurrents TNIC"),
    "marge_op_tnic": ("pct", "marge opérationnelle − médiane des concurrents TNIC"),
    "croissance_ca_tnic": ("pct", "croissance du CA − médiane des concurrents TNIC"),
    "ppi_croissance_12m": ("log", "croissance sur 12 mois des prix à la production de l'industrie (BLS PPI, 6 mois de retard)"),
    "ppi_pression_prix": ("log", "croissance des prix de vente de l'industrie − croissance des salaires du secteur (QCEW)"),
    "ftd_valeur_cap": ("nb", "log(1 + 10 000 × défauts de livraison du mois en $ / capitalisation) (SEC, 30 jours de retard)"),
    "ftd_anormal": ("nb", "défauts de livraison − leur moyenne des 12 mois précédents"),
    "qcew_croissance_salaire": ("log", "croissance sur un an du salaire moyen du secteur NAICS (QCEW nationale, privé ; année N visible au 1er décembre N+1)"),
    "qcew_croissance_emploi": ("log", "croissance sur un an de l'emploi du secteur NAICS (QCEW nationale, privé)"),
    "qcew_pression_salariale": ("nb", "croissance des salaires du secteur (log) × effectifs_par_mdollar (canal main-d'œuvre)"),
    "effectifs_par_mdollar": ("nb", "log(1 + salariés déclarés dans la section 1 du 10-K par million de dollars de CA)"),
    "montant_contrats_ca": ("pct", "Montant des contrats 8-K 1.01 avec la paire (lu par Fino1, citation vérifiée) / CA"),
    "decote_somme_parties": ("pct", "Valeur d'entreprise / somme des parties − 1 (segments classés par Fino1, multiple "
                                    "EV / résultat opérationnel médian du secteur)"),
    "regles_secteur_12m": ("nb", "Federal Register : log(1 + règles finales des agences du secteur, 12 mois) − même "
                                  "mesure 12 mois plus tôt"),
    "regles_significatives_secteur_12m": ("nb", "Federal Register : log(1 + règles finales significatives des agences "
                                                "du secteur, 12 mois)"),
    "part_non_annulable": ("pct", "Engagements d'achat non annulables / (engagements d'achat + loyers futurs) (XBRL)"),
    "articles_1m": ("nb", "Articles de presse citant l'entreprise publiés depuis la décision précédente (log, FNSPID)"),
    "attention_anormale": ("nb", "Articles du mois − moyenne des 12 mois précédents (log, FNSPID)"),
    "mois_depuis_ipo": ("nb", "Mois depuis l'introduction en bourse (Jay Ritter, IPO depuis 1975)"),
    "age_entreprise": ("nb", "Années depuis la fondation (Jay Ritter pour les IPO depuis 1975 ; sinon Wikidata P571 par CIK)"),
    "ipo_capital_risque": ("nb", "IPO soutenue par du capital-risque (1) ou non (0)"),
    "ipo_double_classe": ("nb", "Double classe d'actions à l'IPO (1) ou non (0)"),
    # ajouts : expositions (bêtas sur 60 mois du rendement hors marché)
    "expo_taux_10a": ("nb", "Bêta à la variation du taux à 10 ans (rendement mensuel par point de taux)"),
    "expo_pente": ("nb", "Bêta à la variation de la pente 10 ans − 2 ans"),
    "expo_credit": ("nb", "Bêta à la variation de l'écart de crédit BAA − 10 ans"),
    "expo_petrole": ("nb", "Bêta au rendement du pétrole"),
    "expo_vix": ("nb", "Bêta à la variation du VIX"),
    "expo_dollar": ("nb", "Bêta au rendement du dollar"),
    "expo_secteur": ("nb", "Bêta au rendement de son secteur FF49 (hors marché)"),
    "expo_theme_valeur": ("nb", "Bêta au thème valeur (signaux OSAP « valuation »)"),
    "expo_theme_momentum": ("nb", "Bêta au thème momentum"),
    "expo_theme_rentabilite": ("nb", "Bêta au thème rentabilité"),
    "expo_theme_investissement": ("nb", "Bêta au thème investissement"),
    "expo_theme_accruals": ("nb", "Bêta au thème accruals"),
    "expo_theme_financement": ("nb", "Bêta au thème financement externe et levier"),
    "expo_theme_liquidite": ("nb", "Bêta au thème liquidité"),
    "expo_theme_risque": ("nb", "Bêta au thème risque et volatilité"),
}


def unite(col, doc_osap=None):
    """(format, définition) d'une colonne du panneau."""
    if col in U:
        return U[col]
    if col.endswith("_sect") and col[:-5] in U:
        f, d = U[col[:-5]]
        return f, d + " — rang calculé à l'intérieur du secteur"
    if col.startswith("a_") or col in ("historique_court", "ebitda_negatif"):
        return "presence", "Drapeau de présence de la donnée"
    if col.startswith("osap_"):
        d = (doc_osap or {}).get(col[5:], "Signal académique Open Source Asset Pricing")
        return "osap", d
    return "nb", col


# ------------------------------------------------------------------ provenance (affichée dans l'explorateur)
# Chaque source : nom, fournisseur, contenu, règle de datation (quand la donnée devient utilisable), période, lien.
SOURCES = {
    "cours": {
        "nom": "Cours quotidiens", "fournisseur": "Yahoo Finance ; Tiingo et FNSPID pour les sociétés radiées (séries "
                                                     "vérifiées par les prix CRSP et l'identité de la société)",
        "contenu": "Clôtures ajustées et brutes, volumes, splits, depuis 1999.",
        "datation": "Séances jusqu'à la clôture du jour de décision (dernière séance du mois) ; l'ordre simulé s'exécute à l'ouverture suivante.",
        "periode": "1999 → aujourd'hui", "lien": "https://finance.yahoo.com"},
    "sec_comptes": {
        "nom": "Comptes XBRL des 10-K et 10-Q", "fournisseur": "SEC EDGAR (companyfacts)",
        "contenu": "Bilan, compte de résultat et flux de trésorerie publiés par chaque entreprise.",
        "datation": "Un chiffre n'est utilisable qu'après la date de son dépôt ; on garde la première valeur publiée, "
                    "jamais les corrections ultérieures. 12 mois = 4 trimestres consécutifs.",
        "periode": "2009 → aujourd'hui (XBRL obligatoire)", "lien": "https://www.sec.gov/edgar/sec-api-documentation"},
    "cap": {
        "nom": "Capitalisation", "fournisseur": "CRSP via la base Backus-Conlon-Sinkinson (actions de chaque classe, "
                                                "1999 → 2017) ; SEC ensuite (page de garde des 10-K / 10-Q) × Yahoo",
        "contenu": "Capitalisation de la classe cotée (comme la pondération S&P) ; une entreprise à plusieurs classes "
                   "cotées forme un seul nœud. Vrais splits seulement (table corrigée quand Yahoo confond scission "
                   "et split).",
        "datation": "Actions CRSP visibles 45 jours après la fin du trimestre ; SEC à la date du dépôt ; cours de "
                    "clôture du jour de décision.",
        "periode": "1999 → aujourd'hui", "lien": "https://doi.org/10.7910/DVN/ZRH3EU"},
    "valorisation": {
        "nom": "Ratios de valorisation", "fournisseur": "SEC EDGAR (comptes) + Yahoo (capitalisation)",
        "contenu": "Un chiffre comptable des comptes SEC rapporté à la capitalisation ou à la valeur d'entreprise.",
        "datation": "Comptes connus au dépôt, cours de clôture du jour de décision.",
        "periode": "2009 → aujourd'hui", "lien": "https://www.sec.gov/edgar/sec-api-documentation"},
    "osap": {
        "nom": "Open Source Asset Pricing", "fournisseur": "Chen et Zimmermann (openassetpricing.com)",
        "contenu": "Plus de 200 signaux publiés dans la recherche académique, recalculés action par action "
                   "(clé PERMNO). Les 80 mieux couverts sont gardés.",
        "datation": "Valeur du mois, avec les délais de publication comptable propres à chaque signal.",
        "periode": "1926 → 2024", "lien": "https://www.openassetpricing.com"},
    "treize_f": {
        "nom": "Déclarations 13F des gérants", "fournisseur": "Backus, Conlon et Sinkinson (1999 → 2013, CC0) ; "
                                                            "SEC Form 13F Data Sets (2013 → )",
        "contenu": "Positions trimestrielles de chaque gérant de plus de 100 M$ en actions américaines.",
        "datation": "Un trimestre n'est visible qu'à partir de la première décision suivant sa fin + 45 jours "
                    "(délai légal), et seulement avec les dépôts déjà faits.",
        "periode": "1999 → aujourd'hui", "lien": "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets"},
    "huit_k": {
        "nom": "Formulaires 8-K", "fournisseur": "SEC EDGAR (index des dépôts et items déclarés)",
        "contenu": "Annonces d'événements importants : résultats, contrats, acquisitions, dette, dirigeants…",
        "datation": "Date d'acceptation du dépôt par la SEC. L'importance d'un événement est divisée par 2 chaque mois.",
        "periode": "1994 → aujourd'hui", "lien": "https://www.sec.gov/edgar/search/"},
    "finra": {
        "nom": "Ventes à découvert", "fournisseur": "FINRA (short interest et volumes Reg SHO)",
        "contenu": "Positions vendues à découvert deux fois par mois ; volumes quotidiens vendus à découvert.",
        "datation": "Positions : date de règlement + 10 jours (publication) ; volumes : jusqu'au jour de décision.",
        "periode": "Volumes 2009 → ; positions 2017-12 → ", "lien": "https://www.finra.org/finra-data"},
    "kpss": {
        "nom": "Brevets", "fournisseur": "Kogan, Papanikolaou, Seru et Stoffman (KPSS 2025)",
        "contenu": "Chaque brevet américain délivré, relié à l'entreprise cotée qui le détient, avec sa classe "
                   "technologique (CPC) et sa valeur estimée par la réaction du cours le jour de la délivrance.",
        "datation": "Date de délivrance du brevet.",
        "periode": "1926 → fin 2025", "lien": "https://github.com/KPSS2017/Technological-Innovation-Resource-Allocation-and-Growth-Extended-Data"},
    "sec_notes": {
        "nom": "Notes des comptes (XBRL détaillé)", "fournisseur": "SEC Financial Statement and Notes Data Sets",
        "contenu": "Détails des annexes : clients principaux nommés, lignes de crédit et banques, contreparties, "
                   "parties liées, participations, chiffre d'affaires par région.",
        "datation": "Date d'acceptation du dépôt ; un lien expire après 15 mois sans republication.",
        "periode": "2009 → aujourd'hui", "lien": "https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets"},
    "expositions": {
        "nom": "Expositions économiques", "fournisseur": "FRED (taux, pente, crédit, pétrole, VIX, dollar), "
                                                         "Kenneth French (49 secteurs), OSAP (thèmes)",
        "contenu": "Régression sur 60 mois (24 au minimum) du rendement de l'action hors marché sur la variation "
                   "de chaque facteur.",
        "datation": "Rendements mensuels et séries jusqu'au jour de décision.",
        "periode": "1999 → aujourd'hui", "lien": "https://fred.stlouisfed.org"},
    "secteur": {
        "nom": "Secteur et siège datés", "fournisseur": "En-têtes des 10-K (SRAF, Loughran et McDonald) ; "
                                                        "49 secteurs de Kenneth French",
        "contenu": "Code SIC et adresse du siège déclarés dans chaque 10-K, convertis en 49 secteurs Fama-French.",
        "datation": "Dernier 10-K déposé avant la décision (pas le secteur actuel, qui introduirait le futur).",
        "periode": "1993 → 2025", "lien": "https://sraf.nd.edu"},
    "indice": {
        "nom": "Composition du S&P 500", "fournisseur": "Historique public fja05680, recoupé avec Wikipédia",
        "contenu": "Liste des membres chaque jour ; le poids d'un membre = sa capitalisation / la somme des "
                   "capitalisations des membres.",
        "datation": "Membres du jour de la décision.",
        "periode": "1996 → aujourd'hui", "lien": "https://github.com/fja05680/sp500"},
    "tnic": {
        "nom": "Concurrents TNIC", "fournisseur": "Hoberg et Phillips",
        "contenu": "Similarité entre les descriptions de produits des 10-K de deux entreprises.",
        "datation": "Année de 10-K publiée avant la décision.",
        "periode": "1988 → 2023", "lien": "https://hobergphillips.tuck.dartmouth.edu"},
    "ppi": {
        "nom": "Prix à la production par industrie (PPI)", "fournisseur": "Bureau of Labor Statistics (série PC)",
        "contenu": "Indices mensuels des prix à la production des industries NAICS à 3 chiffres ; industrie de l'entreprise "
                   "déduite de son code SIC daté.",
        "datation": "Mois m − 6 (le fichier ne garde que la valeur révisée ; les révisions durent 4 à 5 mois).",
        "periode": "1998 → aujourd'hui", "lien": "https://www.bls.gov/ppi/"},
    "ftd": {
        "nom": "Défauts de livraison", "fournisseur": "SEC (fails-to-deliver)",
        "contenu": "Soldes quotidiens de titres non livrés au-dessus du seuil de publication, en dollars.",
        "datation": "Règlement + 30 jours (publication bimensuelle).", "periode": "2009-07 → aujourd'hui",
        "lien": "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"},
    "cboe_cftc": {
        "nom": "Volatilité implicite (Cboe) et positions des spéculateurs (CFTC)", "fournisseur": "Cboe ; CFTC",
        "contenu": "SKEW, VVIX, pente VIX 3 mois / VIX ; position nette des non-commerciaux / open interest sur le "
                   "S&P 500, le taux 10 ans, le pétrole, l'or et le dollar (nœuds facteurs).",
        "datation": "Cboe : clôture du jour de décision ; CFTC : rapport du mardi, date de publication prudente = mardi + 7 jours.",
        "periode": "1990 / 1986 → aujourd'hui", "lien": "https://www.cftc.gov/MarketReports/CommitmentsofTraders/"},
    "qcew": {
        "nom": "Emploi et salaires par secteur (QCEW)", "fournisseur": "Bureau of Labor Statistics (BLS), Quarterly "
                                                                      "Census of Employment and Wages",
        "contenu": "Emploi moyen et salaire moyen annuels du secteur privé, national, par secteur NAICS (2 et 3 chiffres) ; "
                   "secteur de l'entreprise déduit de son code SIC daté.",
        "datation": "L'année N n'est utilisable qu'à partir du 1er décembre N+1 (publication vers septembre N+1) ; "
                    "archive révisée.",
        "periode": "1990 → 2025", "lien": "https://www.bls.gov/cew/downloadable-data-files.htm"},
    "edgar_corpus": {
        "nom": "Textes des 10-K", "fournisseur": "EDGAR-CORPUS (10-K de la SEC découpés par section)",
        "contenu": "Similarité de chaque 10-K avec celui de l'année précédente, section par section (Lazy Prices).",
        "datation": "Date de dépôt du 10-K (liste des dépôts SEC) ; à défaut, clôture de l'exercice + 100 jours.",
        "periode": "1993 → 2020", "lien": "https://huggingface.co/datasets/eloukas/edgar-corpus"},
    "vtnic": {
        "nom": "Liens verticaux VTNIC", "fournisseur": "Fresard, Hoberg et Phillips",
        "contenu": "Potentiel vertical orienté (amont → aval) entre les vocabulaires de produits des 10-K, 10 % des "
                   "paires les plus liées. Ne retrouve pas les liens clients des Notes (DEC-82) : gardé, l'agent juge.",
        "datation": "Exercice y utilisable au 1er juillet y+1.",
        "periode": "1989 → 2023", "lien": "https://faculty.marshall.usc.edu/Gerard-Hoberg/FresardHobergPhillipsDataSite/"},
    "inities": {
        "nom": "Formulaires d'initiés 3, 4, 5", "fournisseur": "SEC, Insider Transactions Data Sets",
        "contenu": "Rôles (administrateur, dirigeant) et transactions sur le marché libre de chaque déclarant.",
        "datation": "Date de dépôt du formulaire, strictement avant la décision.",
        "periode": "2006 → 2026",
        "lien": "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"},
    "fnspid": {
        "nom": "Articles de presse", "fournisseur": "FNSPID (Dong et al. 2024 : Benzinga, Nasdaq…)",
        "contenu": "Date, symbole et adresse de chaque article ; texte non lu.",
        "datation": "Utilisable le lendemain de la parution.", "periode": "1999 → 2023",
        "lien": "https://huggingface.co/datasets/Zihan1004/FNSPID"},
    "ritter": {
        "nom": "IPO depuis 1975", "fournisseur": "Jay Ritter (Université de Floride)",
        "contenu": "Date d'IPO, année de fondation, capital-risque, double classe, par PERMNO.",
        "datation": "Faits du prospectus, connus à l'IPO.", "periode": "1975 → 2025",
        "lien": "https://site.warrington.ufl.edu/ritter/ipo-data/"},
    "calcul": {
        "nom": "Calcul interne", "fournisseur": "invest_graphe",
        "contenu": "Drapeau ou mesure calculée à partir des autres données du panneau.",
        "datation": "Mêmes règles que les données dont il dépend.", "periode": "—", "lien": ""},
}

# source(s) de chaque arête du graphe (clé = relation du panneau)
SOURCES_RELATIONS = {
    "correlation": ["cours"], "tnic": ["tnic"], "brevets": ["kpss"], "clients": ["sec_notes"],
    "fournisseurs": ["sec_notes"], "participations": ["sec_notes"], "contrats": ["huit_k"],
    "actionnaires_communs": ["treize_f", "cap"], "amont_vtnic": ["vtnic"], "aval_vtnic": ["vtnic"],
    "dirigeants_communs": ["inities"], "evenements": ["huit_k"], "co_mentions": ["fnspid"],
}

_PRIX = {"mom_1", "mom_3", "mom_6_1", "mom_12_1", "vol_1m", "vol_12m", "beta_12m", "idio_12m", "max_1m", "skew_12m",
         "haut_52s", "liquidite"}
_VALO = {"bm", "ep", "sp", "cfp", "ebitda_ev", "ebit_ev", "fcf_ev", "fcf_ev_avant_sbc", "rachats_capitalisation",
         "rendement_dividende"}


def source(col):
    """Clé(s) de SOURCES d'où vient une colonne du panneau."""
    c = col[:-5] if col.endswith("_sect") else col
    # colonnes de voisins (09/12/2026) : EN PREMIER (un suffixe « _tnic » est capté plus bas par la valeur relative)
    if c.startswith("voisins_r1_") or c.startswith("voisins_r12_"):     # cours des liés + source de la relation
        rel_ = c.split("_", 2)[2]
        return ["cours"] + [x for x in SOURCES_RELATIONS.get(rel_, []) if x != "cours"]
    if c in ("retournement_secteur_1m", "saisonnalite_meme_mois"):
        return ["cours"]
    if c.startswith("a_voisins_"):
        return SOURCES_RELATIONS.get(c[len("a_voisins_"):], ["calcul"])
    if c in _PRIX:
        return ["cours"]
    if c == "taille":
        return ["cap"]
    if c in _VALO:
        return ["valorisation"]
    if c.startswith("osap_") or c == "a_osap":
        return ["osap"]
    if c in ("part_institutionnelle", "part_indicielle", "nb_detenteurs", "concentration_detenteurs",
             "flux_institutionnels_3m", "a_13f", "rotation_detenteurs", "flux_detenteurs"):
        return ["treize_f", "cap"]
    if c == "evt_annonce_sortie_indice":
        return ["indice"]
    if c == "participations_membres":
        return ["sec_notes"]
    if c.startswith("evt_") or c in ("jours_depuis_resultats",):
        return ["huit_k"]
    if c in ("similarite_totale_concurrents", "fluidite_produits"):
        return ["tnic"]
    if c in ("achats_inities_6m", "ventes_inities_6m", "acheteurs_inities_6m"):
        return ["inities", "cap"] if c != "acheteurs_inities_6m" else ["inities"]
    if c in ("articles_1m", "attention_anormale"):
        return ["fnspid"]
    if c in ("mois_depuis_ipo", "age_entreprise", "ipo_capital_risque", "ipo_double_classe"):
        return ["ritter"]
    if c.startswith("similarite_10k") or c == "variation_longueur_10k":
        return ["edgar_corpus"]
    if c.endswith("_tnic"):
        return ["tnic", "sec_comptes"]
    if c.startswith("ppi_"):
        return ["ppi"] + (["qcew"] if c == "ppi_pression_prix" else [])
    if c.startswith("ftd_"):
        return ["ftd", "cap"]
    if c.startswith("expo_vol_") or c.startswith("expo_cftc_"):
        return ["cboe_cftc", "cours"]
    if c in ("qcew_croissance_salaire", "qcew_croissance_emploi"):
        return ["qcew"]
    if c == "qcew_pression_salariale":
        return ["qcew"] + source("effectifs_par_mdollar")
    if c in ("vad_part_capital", "jours_couverture_vad", "part_volume_vad", "a_vad"):
        return ["finra", "cap"] if c == "vad_part_capital" else ["finra"]
    if c in ("brevets_12m", "valeur_brevets_capitalisation", "a_brevets"):
        return ["kpss"]
    if c in ("concentration_clients", "part_ventes_etat", "part_ca_hors_usa", "influence_clients", "a_notes_clients",
             "banques_preteuses", "part_ca_europe", "part_ca_asie", "part_ca_ameriques_hors_usa", "nb_segments",
             "concentration_segments", "dispersion_marges_segments", "couverture_change_ca", "couverture_matieres_ca",
             "couverture_taux_dette", "part_dette_taux_variable",
             "a_ca_geo"):
        return ["sec_notes"]
    if c.startswith("expo_") or c == "a_expositions":
        return ["expositions", "cours"]
    if c in ("a_comptes", "a_historique_12m", "historique_court", "a_marge_brute", "a_ebitda", "a_dette",
             "ebitda_negatif"):
        return ["calcul"]
    return ["sec_comptes"]


# comment lire l'unité de chaque format
FORMATS = {
    "pct": "Pourcentage.", "pp": "Écart en points de pourcentage.", "x": "Multiple (fois).", "nb": "Nombre sans unité.",
    "jours": "Nombre de jours calendaires.", "usd_log": "Montant en dollars.", "usd_log1p": "Montant en dollars.",
    "compte_log1p": "Nombre (compté).", "presence": "Oui / non : la donnée existe-t-elle ce mois-ci ?",
    "osap": "Valeur brute du signal, dans l'unité de l'article d'origine.",
}
