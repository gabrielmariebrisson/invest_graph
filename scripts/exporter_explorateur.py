"""Exporte TOUS les mois utilisables du panneau vers l'explorateur interactif (resultats/verification/explorateur.html).

Page : définitions, sources, série de performance ; un fichier par mois dans resultats/verification/explorateur_mois/
AAAA-MM.js (JSON gzip + base64, chargé à la demande par une balise <script> : marche en ouvrant le fichier, sans
serveur). Pour chaque mois (2010-06 → fin de la validation, jamais la période de test) : membres (attributs en
centiles et valeurs brutes, secteur et ville datés, poids), disposition « force » partant de celle du mois précédent,
arêtes des 12 relations, paires candidates « actionnaires communs », entités annexes (État, banques, régions,
facteurs, thèmes, secteurs, fonds : état du mois et 80 liens les plus forts), en couronne par type.
Performance : évaluation walk-forward du scoreur (evaluation_walk_forward_mois.csv, DEC-94, DEC-96), hors échantillon.
Aucun rendement n'est exporté dans les mois du graphe.
Usage : python scripts/exporter_explorateur.py [AAAA-MM …]   (sans argument : tous les mois)
"""
import base64
import gzip
import json
import os
import re
import sys
import zipfile

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees.panneau import Panneau  # noqa: E402

PREMIER_MOIS = "1999-01"          # tout le panneau ; avant 2010-06 (DEC-65) : données partielles, signalées dans la page
DEBUT_COMPLET = "2010-06"
# période de test (2023-01 →) : GRAPHE SEULEMENT (membres, liens, attributs connus à la décision), sur décision de
# l'utilisateur du 29/11/2026 ; aucun rendement, aucune performance ; chaque export est noté dans journal_test.jsonl
AVEC_TEST = True
K_ANNEXE = 80                     # liens exportés par entité annexe (les plus forts en valeur absolue)
LIBELLES = {"correlation": "Corrélation résiduelle (12 mois)", "tnic": "Concurrents (TNIC)", "brevets": "Brevets (KPSS)",
            "clients": "Clients nommés (Notes SEC)", "fournisseurs": "Fournisseurs (Notes SEC)",
            "participations": "Participations (mise en équivalence)", "contrats": "Contrats importants (8-K 1.01)",
            "amont_vtnic": "Fournisseurs probables (VTNIC)",
            "aval_vtnic": "Clients probables (VTNIC)", "dirigeants_communs": "Dirigeants communs (formulaires 3/4/5)", "evenements": "Événements (8-K 1.01 fusion, 1.02, 2.01 ; ½ par mois)", "co_mentions": "Co-mentions dans la presse (FNSPID, 3 mois)", "actionnaires_communs": "Actionnaires communs (13F)"}
REL = list(LIBELLES.values())       # remplacé par l'ordre du panneau dans main()
K_CANDIDATS = 20      # paires candidates par entreprise et par mesure ; le filtre k (≤ 20) se règle dans la page


def candidats_actionnaires(pa, m, idx, pos_de):
    from ig.donnees.treize_f import candidats
    d = candidats(pa, m, idx, K_CANDIDATS)
    return [[pos_de[int(a)], pos_de[int(b)], round(float(w), 5), round(float(h), 5), int(n)]
            for a, b, w, h, n in zip(d["i"], d["j"], d["fcap_tous"], d["fcap_hors_indiciels"], d["n_communs"])]


def actuels_verifies(tickers):
    """Symboles de l'univers cotés AUJOURD'HUI par la même société (CIK de la table SEC actuelle = CIK de l'entité) ; un
    symbole repris par une autre société (BBT : Beacon Financial ; LB : LandBridge) n'en fait pas partie."""
    d = json.load(open(chemin("donnees", "brut", "sec", "company_tickers_exchange.json")))
    tk = pd.DataFrame(d["data"], columns=d["fields"])
    cik_actuel = {t.replace(".", "-"): int(c) for t, c in zip(tk["ticker"], tk["cik"])}
    cik_de = ciks_univers()
    return {t for t in tickers if t in cik_actuel and cik_de.get(t) == cik_actuel[t]}


def ciks_univers():
    """symbole → CIK de l'entité : univers, complété par les sorties de l'indice (une seule construction, partagée)."""
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet")).dropna(subset=["cik"])
    cik_de = dict(zip(u["symbole"].str.replace(".", "-"), u["cik"].astype(int)))
    s = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    cik_de.update({k: int(v) for k, v in zip(s["symbole"], s["cik"]) if pd.notna(v)})
    return cik_de


def noms_societes(tickers):
    """Nom lisible par entité : table SEC des tickers actuels ; radiés (T:, F:) : nom SEC retrouvé ; sinon nom SEC du
    CIK de l'univers (submissions)."""
    d = json.load(open(chemin("donnees", "brut", "sec", "company_tickers_exchange.json")))
    tk = pd.DataFrame(d["data"], columns=d["fields"])
    nom = {t.replace(".", "-"): n for t, n in zip(tk["ticker"], tk["name"])}
    cik_actuel = {t.replace(".", "-"): int(c) for t, c in zip(tk["ticker"], tk["cik"])}
    s = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    for r in s.itertuples():
        n = r.nom_sec if isinstance(r.nom_sec, str) else r.nom_wiki
        if isinstance(n, str):
            nom["T:" + r.symbole] = n
            nom["F:" + r.symbole] = n
            nom["K:" + r.symbole] = n
    cik_de = ciks_univers()
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    noms_z = set(z.namelist())
    out = {}
    for t in tickers:
        c = cik_de.get(re.sub(r"^[TFK]:", "", t))
        # symbole repris par une autre société (BBT : Beacon Financial, pas BB&T ; CCU : Cervecerías Unidas, pas Clear
        # Channel) : le nom du détenteur ACTUEL n'est gardé que si son CIK est celui de l'entité (audit du 09/12/2026)
        if t in nom and not (c and t in cik_actuel and cik_actuel[t] != c):
            out[t] = nom[t]
            continue
        f = "CIK%010d.json" % c if c else None
        if f and f in noms_z:
            import orjson
            out[t] = orjson.loads(z.read(f)).get("name", t)
        else:
            out[t] = t
    return out


# ---- textes affichés : noms SEC (majuscules, suffixes d'État « /DE/ », « , The ») → noms lisibles
SIGLES = {"AES", "IBM", "AMD", "EOG", "CME", "UPS", "FMC", "DTE", "CMS", "HCA", "CVS", "AIG", "AT&T", "BB&T", "M&T", "US",
          "USA", "II", "III", "IV", "NA", "N.A.", "ADR", "NVR", "KLA", "PG&E", "CBS", "NCR", "EQT", "LKQ", "NRG", "AMC",
          "ADT", "ABC", "AOL", "TJX", "PVH", "ICE", "IPG", "WEC", "WW", "RH", "HP", "HD", "GE", "3M", "MSCI", "CF", "PPG",
          "PPL", "PNC", "CSX", "CBOE", "IDEXX", "IQVIA", "LLC", "LP", "L.P.", "NV", "N.V.", "SA", "S.A.", "AG", "SE", "REIT",
          "ETF", "UDR", "DXC", "HRB", "SBA", "CDW", "AXP", "ONEOK", "AFLAC", "CH", "XL", "ZTS", "AMETEK", "MGM", "ANSYS",
          "FLIR", "EMC", "MBIA", "SLM", "PMC", "BMC", "CA", "TE", "NXP", "WR", "STERIS", "J.M.", "C.H.", "W.W.", "H&R"}
SUFFIXES = {"INC": "Inc.", "INC.": "Inc.", "CORP": "Corp.", "CORP.": "Corp.", "CO": "Co.", "CO.": "Co.", "LTD": "Ltd",
            "LTD.": "Ltd", "PLC": "plc", "COMPANY": "Company", "CORPORATION": "Corporation", "INCORPORATED": "Inc.",
            "HOLDINGS": "Holdings", "GROUP": "Group", "TRUST": "Trust", "BANCORP": "Bancorp", "BANCORPORATION": "Bancorporation",
            "&": "&", "OF": "of", "AND": "and", "THE": "The", "DE": "de", "FOR": "for"}
SPECIAUX = {"JPMORGAN": "JPMorgan", "MCCORMICK": "McCormick", "MCDONALD'S": "McDonald's", "MCDONALDS": "McDonald's",
            "MCKESSON": "McKesson", "MCGRAW": "McGraw", "MCGRAW-HILL": "McGraw-Hill", "KEYCORP": "KeyCorp",
            "BLACKROCK": "BlackRock", "PAYPAL": "PayPal", "EBAY": "eBay", "FEDEX": "FedEx", "NETAPP": "NetApp",
            "CARMAX": "CarMax", "DAVITA": "DaVita", "AUTOZONE": "AutoZone", "AUTONATION": "AutoNation", "MOTOROLA": "Motorola",
            "SUNTRUST": "SunTrust", "EXXONMOBIL": "ExxonMobil", "CENTERPOINT": "CenterPoint", "FIRSTENERGY": "FirstEnergy",
            "NEXTERA": "NextEra", "PEPSICO": "PepsiCo", "DUPONT": "DuPont", "CONOCOPHILLIPS": "ConocoPhillips",
            "MASTERCARD": "Mastercard", "HEALTHSOUTH": "HealthSouth", "SALESFORCE.COM": "Salesforce.com",
            "PRICELINE.COM": "Priceline.com", "E*TRADE": "E*Trade", "T-MOBILE": "T-Mobile", "ALPHABET": "Alphabet",
            "PNC": "PNC", "BNY": "BNY", "ST": "St", "MT": "Mt", "FT": "Ft", "L3HARRIS": "L3Harris", "L-3": "L-3",
            "LYONDELLBASELL": "LyondellBasell", "NVIDIA": "NVIDIA", "IPG": "IPG", "MOTOROLA": "Motorola", "FMR": "FMR", "NORTHROP": "Northrop", "IHS": "IHS", "NASDAQ": "Nasdaq"}
INVERSES = {"PRICE T ROWE GROUP": "T. Rowe Price Group", "PRICE T ROWE ASSOCIATES": "T. Rowe Price Associates",
            "SMUCKER J M CO": "J.M. Smucker Co.", "ROBINSON C H WORLDWIDE": "C.H. Robinson Worldwide",
            "GRAINGER W W": "W.W. Grainger", "BLOCK H & R": "H&R Block", "BARD C R": "C.R. Bard",
            "DONNELLEY R R & SONS": "R.R. Donnelley & Sons", "PENNEY J C CO": "J.C. Penney Co.", "HEINZ H J CO": "H.J. Heinz Co.",
            "REYNOLDS R J TOBACCO HOLDINGS": "R.J. Reynolds Tobacco Holdings", "CH ROBINSON WORLDWIDE": "C.H. Robinson Worldwide", "SCHWAB CHARLES CORP": "Charles Schwab Corp.",
            "LAUDER ESTEE COMPANIES": "Estée Lauder Companies", "DISNEY WALT CO": "Walt Disney Co.",
            "HORMEL FOODS": "Hormel Foods"}


def _mot(w):
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}[A-Za-z]?\.?,?", w):         # sigles à points : U.S., N.A., J.M.
        return w.upper()
    m = re.match(r"^(\W*)(.*?)([,.;:]*)$", w)               # ponctuation collée (« AUTONATION, »)
    if m and (m.group(1) or m.group(3)) and m.group(2):
        return m.group(1) + _mot(m.group(2)) + m.group(3)
    u = w.upper()
    if u in SPECIAUX:
        return SPECIAUX[u]
    if u in SIGLES:
        return u
    if u in SUFFIXES:
        return SUFFIXES[u]
    lettres = re.sub(r"[^A-Z]", "", u)
    if 2 <= len(lettres) <= 4 and not re.search(r"[AEIOUY]", lettres):   # sigle sans voyelle : PNC, CSX, PPG…
        return u
    out = "-".join(x[:1].upper() + x[1:].lower() for x in w.split("-"))
    return re.sub(r"'S\b", "'s", re.sub(r"'s\b", "'s", out))


def joli_nom(n):
    """Nom SEC → nom lisible : suffixes d'État (« /DE/ ») et « , The » retirés, noms inversés de la SEC remis à
    l'endroit (« PRICE T ROWE GROUP » → « T. Rowe Price Group »), majuscules → casse normale (sigles conservés)."""
    if not isinstance(n, str) or not n:
        return n
    n = re.sub(r"(\s*[/\\][A-Za-z]{2,3}[/\\]?)+\s*$", "", n.strip())     # « /DE/ », « \DE\ »
    n = re.sub(r"\s*[/\\]\s*$", "", n)
    n = re.sub(r",?\s+THE$", "", n, flags=re.I).strip(" ,")
    base = re.sub(r"[,.]", "", n).upper()
    for k, v in INVERSES.items():
        if base.startswith(k):
            return v
    lettres = [c for c in n if c.isalpha()]
    if lettres and sum(c.isupper() for c in lettres) / len(lettres) > 0.7:
        n = " ".join(_mot(w) for w in n.split())
    else:                                                    # déjà en casse normale : corrige « Jpmorgan », « People'S »
        n = " ".join(w.upper() if re.fullmatch(r"(?:[A-Za-z]\.){2,}[A-Za-z]?\.?,?", w)
                     else SPECIAUX[w.upper()] if w.upper() in SPECIAUX
                     else (_mot(w) if len(re.sub(r"[^A-Za-z]", "", w)) >= 4 and w.isupper() else w)
                     for w in n.split())
        n = re.sub(r"'S\b", "'s", n)
    return re.sub(r"\.\.+", ".", n.replace(" ,", ","))


# villes : « HOUSTON|TX » → « Houston (TX) » ; codes EDGAR hors États-Unis les plus fréquents
PAYS_EDGAR = {"X0": "Royaume-Uni", "V8": "Suisse", "L2": "Irlande", "D0": "Bermudes", "E9": "Îles Caïmans",
              "A6": "Canada", "A1": "Canada", "K3": "Hong Kong", "N4": "Pays-Bas", "I0": "France", "2M": "Allemagne"}


def jolie_ville(v):
    if not isinstance(v, str) or "|" not in v:
        return v
    c, e = v.split("|", 1)
    c = " ".join(_mot(w) if w.upper() not in SUFFIXES else w.capitalize() for w in c.split())
    return "%s (%s)" % (c, PAYS_EDGAR.get(e, e))


# secteurs Fama-French en français (FF49 indices 0–48 ; grands secteurs FF12 : 100–111)
FF49_FR = ["Agriculture", "Produits alimentaires", "Confiserie et boissons", "Bière et spiritueux", "Tabac",
           "Loisirs", "Divertissement", "Imprimerie et édition", "Biens de consommation", "Habillement", "Santé",
           "Équipement médical", "Pharmacie", "Chimie", "Caoutchouc et plastiques", "Textile", "Matériaux de construction",
           "Construction", "Acier", "Produits fabriqués", "Machines", "Équipement électrique", "Automobiles et camions",
           "Aéronautique", "Construction navale et ferroviaire", "Défense", "Métaux précieux", "Mines (hors métaux précieux)",
           "Charbon", "Pétrole et gaz", "Services aux collectivités", "Télécommunications", "Services aux particuliers",
           "Services aux entreprises", "Ordinateurs", "Logiciels", "Équipement électronique", "Instruments de mesure",
           "Fournitures (papier…)", "Emballages", "Transport", "Commerce de gros", "Commerce de détail",
           "Restaurants et hôtels", "Banques", "Assurance", "Immobilier", "Services financiers", "Autres"]
FF12_FR = ["Biens de consommation non durables", "Biens de consommation durables", "Industrie manufacturière",
           "Énergie", "Chimie", "Équipement technologique", "Télécommunications", "Services aux collectivités",
           "Commerce", "Santé", "Finance", "Autres"]


def noms_ff49():
    """Noms des secteurs en français : FF49 (0–48) et, pour les petits secteurs regroupés, FF12 (100–111)."""
    out = {k: v for k, v in enumerate(FF49_FR)}
    out.update({100 + k: v + " (grand secteur : moins de 10 membres dans le secteur fin)" for k, v in enumerate(FF12_FR)})
    return out


def groupe_colonne(c):
    if c.startswith("osap_") or c == "a_osap":
        return "OSAP (signaux académiques)"
    if c.endswith("_sect"):
        return "Valorisation dans le secteur"
    if c in ("mom_1", "mom_3", "mom_6_1", "mom_12_1", "vol_1m", "vol_12m", "beta_12m", "idio_12m", "max_1m",
             "skew_12m", "haut_52s", "liquidite"):
        return "T-02 Signaux de prix"
    if c in ("taille", "bm", "ep", "sp", "cfp", "ebitda_ev", "ebit_ev", "fcf_ev", "fcf_ev_avant_sbc", "score_lbo",
             "croissance_implicite", "roic", "bfr_ca"):
        return "T-13 / T-07 Valorisation"
    if c in ("dette_nette_ebitda", "dette_nette_actifs", "couverture_interets", "levier"):
        return "T-08 Dette"
    if c in ("acceleration_ca", "effet_ciseaux"):
        return "T-14 Dynamique"
    if c in ("marge_brute", "stabilite_marge", "sga_ca", "rd_ca", "revenus_differes_ca"):
        return "T-09 Concurrence"
    if c in ("dette_a_refinancer_24m", "credit_disponible_actifs", "engagements_achat_ca", "loyers_ca"):
        return "T-08 Dette, liquidité et engagements"
    if c in ("depreciations_actifs", "restructuration_ca", "goodwill_actifs", "carnet_ca", "rachats_capitalisation",
             "rendement_dividende", "publicite_ca", "stocks_actifs"):
        return "T-01 Qualité des bénéfices, carnet, distribution"
    if c in ("carburant_couts", "depots_actifs", "pertes_latentes_fonds_propres", "part_ca_hors_usa", "part_ventes_etat",
             "part_ca_europe", "part_ca_asie", "part_ca_ameriques_hors_usa", "part_dette_taux_variable",
             "couverture_change_ca", "couverture_matieres_ca", "couverture_taux_dette", "nb_segments",
             "concentration_segments", "dispersion_marges_segments", "similarite_totale_concurrents"):
        return "§6 Canaux : énergie, banques, régions, État"
    if c.startswith("expo_"):
        return "T-08 / T-04 Expositions (bêtas 60 mois)"
    if c in ("part_institutionnelle", "part_indicielle", "nb_detenteurs", "concentration_detenteurs",
             "flux_institutionnels_3m", "a_13f", "rotation_detenteurs", "flux_detenteurs"):
        return "Fonds et indices (13F)"
    if c.startswith("similarite_10k") or c == "variation_longueur_10k":
        return "T-11 Textes des 10-K (Lazy Prices)"
    if c.startswith("evt_") or c in ("jours_depuis_resultats", "surprise_resultats"):
        return "T-15 / T-16 Événements (8-K)"
    if c in ("vad_part_capital", "jours_couverture_vad", "part_volume_vad", "a_vad"):
        return "T-02 Ventes à découvert (FINRA)"
    if c in ("brevets_12m", "valeur_brevets_capitalisation", "a_brevets"):
        return "T-10 Innovation (brevets)"
    if c in ("concentration_clients", "influence_clients", "a_notes_clients", "banques_preteuses",
             "participations_membres"):
        return "Position dans le réseau (clients)"
    if c in ("a_comptes", "a_historique_12m", "a_marge_brute", "a_ebitda", "a_dette", "ebitda_negatif", "a_ca_geo",
             "a_expositions"):
        return "Drapeaux"
    return "T-01 / T-13 Qualité et croissance"


GROUPES_EXPL = {
    "T-02 Signaux de prix": "Comment l'action a bougé : tendance (momentum sur 1 à 12 mois), risque (volatilité, bêta), "
        "excès (plus forte hausse, asymétrie), position par rapport au plus haut d'un an, et facilité à l'échanger "
        "(liquidité). Les recherches montrent que la tendance passée prolonge souvent le rendement, et que les actions "
        "très volatiles rapportent moins qu'attendu.",
    "T-13 / T-07 Valorisation": "Le prix payé pour ce que l'entreprise produit : bénéfices, ventes, flux de trésorerie "
        "ou fonds propres rapportés à la capitalisation ou à la valeur d'entreprise (capitalisation + dette nette). "
        "Plus le rendement (ep, cfp, fcf_ev…) est haut, moins l'action est chère.",
    "Valorisation dans le secteur": "Les mêmes ratios de valorisation, mais classés uniquement parmi les entreprises du "
        "même secteur : une banque n'est comparée qu'aux banques. Sépare « chère pour son secteur » de « secteur cher ».",
    "T-08 Dette": "Solidité financière : poids de la dette par rapport aux bénéfices et aux actifs, capacité à payer ses "
        "intérêts. Une dette élevée amplifie les bonnes et les mauvaises nouvelles.",
    "T-08 Dette, liquidité et engagements": "Ce que l'entreprise doit bientôt rembourser, ce qu'elle peut encore "
        "emprunter, et ce à quoi elle s'est engagée hors bilan (achats promis, loyers). Mesure le risque de "
        "refinancement quand le crédit se resserre.",
    "T-14 Dynamique": "Le sens du changement : la croissance accélère-t-elle, les coûts montent-ils plus vite que les "
        "ventes ? Les marchés réagissent souvent avec retard aux inflexions.",
    "T-09 Concurrence": "Pouvoir de prix et dépenses pour défendre sa position : marge brute et sa stabilité, frais "
        "commerciaux, recherche, revenus encaissés d'avance.",
    "T-01 Qualité des bénéfices, carnet, distribution": "Les bénéfices sont-ils propres (peu de dépréciations, de "
        "restructurations ou de goodwill) ? Quelle visibilité (carnet de commandes) ? Combien est rendu aux "
        "actionnaires (rachats, dividendes) ?",
    "T-01 / T-13 Qualité et croissance": "Rentabilité (marges, rendement des fonds propres et des actifs), qualité des "
        "bénéfices (part en trésorerie, accruals) et croissance (ventes, actifs, actions émises, investissements). "
        "Les entreprises rentables et peu dépensières ont historiquement mieux rapporté.",
    "§6 Canaux : énergie, banques, régions, État": "Par où un choc économique atteint l'entreprise : poids du "
        "carburant dans les coûts, dépôts et pertes latentes des banques (taux), part du chiffre d'affaires hors des "
        "États-Unis (dollar), ventes à l'État (budget public).",
    "T-08 / T-04 Expositions (bêtas 60 mois)": "Sensibilité mesurée du rendement de l'action (hors mouvement du marché) "
        "aux taux, au crédit, au pétrole, au VIX, au dollar, à son secteur et aux grands thèmes d'investissement. Un "
        "bêta positif au pétrole : l'action monte quand le pétrole monte.",
    "Fonds et indices (13F)": "Qui détient l'action : part du capital chez les gérants institutionnels, chez les trois "
        "grands gérants indiciels, nombre et concentration des détenteurs, et leurs achats ou ventes récents.",
    "T-15 / T-16 Événements (8-K)": "Nouvelles officielles récentes déposées à la SEC, par famille. La valeur vaut 1 "
        "pour un dépôt du mois, 0,5 pour le mois précédent, 0,25 avant… Elle mesure l'actualité récente de "
        "l'entreprise, pas son contenu (bon ou mauvais).",
    "T-02 Ventes à découvert (FINRA)": "Combien d'investisseurs parient sur la baisse. Une forte vente à découvert "
        "précède en moyenne des rendements plus faibles ; les jours de couverture mesurent le risque de rachat forcé.",
    "T-10 Innovation (brevets)": "Production d'innovations brevetées sur un an et leur valeur estimée par le marché.",
    "Position dans le réseau (clients)": "Dépendance à de gros clients et place dans la chaîne fournisseur → client. "
        "Les nouvelles d'un gros client se transmettent avec retard au fournisseur (Cohen et Frazzini 2008).",
    "OSAP (signaux académiques)": "Signaux publiés dans la recherche en finance, recalculés par Open Source Asset "
        "Pricing. Chaque ligne donne l'article d'origine et le sens de l'effet trouvé.",
    "Drapeaux": "Indique si une famille de données existe pour cette entreprise ce mois-ci. Une valeur manquante est "
        "mise au rang du milieu ; le drapeau permet au modèle de distinguer « moyen » de « inconnu ».",
}


def doc_osap_detaille(doc):
    """Acronyme → [auteurs (année, revue), sens de l'effet, définition détaillée (anglais, tronquée)]."""
    out = {}
    for r in doc.itertuples(index=False):
        sens = {1.0: "rendement futur plus élevé quand le signal est haut",
                -1.0: "rendement futur plus élevé quand le signal est bas"}.get(getattr(r, "Sign"), "")
        ref = "%s (%s, %s)" % (r.Authors, int(r.Year) if pd.notna(r.Year) else "?", r.Journal)
        det = str(r[doc.columns.get_loc("Detailed Definition")])
        det = "" if det == "nan" else (det[:600] + "…" if len(det) > 600 else det)
        out[r.Acronym] = [ref, sens, det]
    return out


ANNEXES_DEF = {
    # type : libellé, libellés des colonnes d'état (Z), sens du lien entreprise → entité (W)
    "etat": ("État fédéral", ["Croissance des contrats sur 3 mois (log)", "Croissance des contrats sur 12 mois (log)",
                              "Part des contrats obtenue par des membres", "Données connues (1 = oui)"],
             "Contrats fédéraux des 12 derniers mois / chiffre d'affaires"),
    "banque": ("Banques", ["Taille (log des actifs)", "Dépôts / actifs", "Ratio Tier 1", "Pertes latentes / fonds propres",
                           "Croissance des prêts sur 12 mois", "Part des dépôts non assurés", "Y-9C connu (1 = oui)",
                           "Call Report connu (1 = oui)"],
               "Banque prêteuse nommée dans un accord de crédit (8-K, Notes)"),
    "region": ("Régions", ["Marché de la région sur 1 mois", "Marché sur 3 mois", "Marché sur 12 mois",
                           "Risque géopolitique (GPR)", "Marché connu (1 = oui)",
                           "Croissance prévue cette année (FMI)", "Croissance prévue l'an prochain (FMI)",
                           "Révision de la prévision de l'an prochain", "Inflation prévue cette année (FMI)",
                           "Prévisions FMI connues (1 = oui)"],
               "Part du chiffre d'affaires réalisée dans la région"),
    "facteur": ("Facteurs économiques", ["Variation sur 1 mois (en écarts-types)", "Sur 3 mois", "Sur 12 mois"],
                "Exposition de l'entreprise au facteur (rang du mois, −0,5 à +0,5)"),
    "theme": ("Thèmes d'investissement", ["Rendement du thème sur 1 mois", "Sur 3 mois", "Sur 12 mois"],
              "Exposition de l'entreprise au thème (rang du mois, −0,5 à +0,5)"),
    "secteur": ("Secteurs (FF49)", ["Rendement du secteur sur 1 mois", "Sur 3 mois", "Sur 12 mois"],
                "Appartenance au secteur"),
    "fonds": ("Fonds (100 plus gros gérants 13F)", ["Rang de taille (0,5 = le plus gros)", "Rotation du portefeuille",
                                                    "Flux (variation d'actifs hors performance)"],
              "Part de l'entreprise détenue par le fonds (13F, visible 45 jours après le trimestre)"),
}
ORDRE_ANNEXES = ["etat", "banque", "region", "facteur", "theme", "secteur", "fonds"]
NOMS_FACTEURS = {"taux_10a": "Taux à 10 ans", "pente": "Pente des taux (10 ans − 3 mois)", "credit": "Écart de crédit",
                 "petrole": "Pétrole", "vix": "Volatilité (VIX)", "dollar": "Dollar", "courbure": "Courbure des taux",
                 "gaz": "Gaz naturel", "cuivre": "Cuivre", "euro": "Euro", "yen": "Yen", "yuan": "Yuan",
                 "taux_3m": "Taux à 3 mois", "taux_2a": "Taux à 2 ans", "inflation": "Inflation (CPI)",
                 "inflation_sj": "Inflation sous-jacente (PCE)", "emploi": "Emploi", "chomage": "Chômage",
                 "production": "Production industrielle", "ventes_detail": "Ventes au détail", "logement": "Mises en chantier",
                 "salaires": "Salaires", "confiance": "Confiance des ménages", "conditions_fin": "Conditions financières (NFCI)",
                 "m2": "Masse monétaire M2", "vol_skew": "Asymétrie des options (SKEW Cboe)",
                 "vol_vvix": "Volatilité du VIX (VVIX)", "vol_pente": "Pente de la volatilité (VIX 3 mois / VIX)",
                 "cftc_sp500": "Spéculateurs : S&P 500 (CFTC)", "cftc_ust10": "Spéculateurs : taux 10 ans (CFTC)",
                 "cftc_wti": "Spéculateurs : pétrole (CFTC)", "cftc_or": "Spéculateurs : or (CFTC)",
                 "cftc_usd": "Spéculateurs : dollar (CFTC)"}
NOMS_REGIONS = {"usa": "États-Unis", "europe": "Europe", "asie": "Asie", "ameriques_hors_usa": "Amériques hors É.-U."}
NOMS_ETAT = {"defense": "Défense (DoD)", "civil": "Agences civiles"}


def nom_theme(t):
    t = t.replace("theme_", "")
    if t.startswith("jkp_"):
        return "JKP : " + t[4:].replace("_", " ")
    if t.startswith("aqr_"):
        return "AQR : " + t[4:].upper()
    return t.replace("_", " ").capitalize()


def noms_fonds_par_mois(p):
    """Rang (0–99) → nom du gérant 13F, pour chaque mois (même règle de visibilité que le panneau : 45 jours)."""
    ft = chemin("donnees", "derive", "fonds_top.parquet")
    if not os.path.exists(ft):
        return {}
    import orjson
    top = pd.read_parquet(ft)
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    noms = {}
    for g in top["gerant"].unique():
        try:
            noms[int(g)] = orjson.loads(z.read("CIK%010d.json" % int(g))).get("name", str(g))
        except KeyError:
            noms[int(g)] = "gérant CIK %d" % int(g)
    rds = np.array(sorted(top["rdate"].unique()), dtype="datetime64[ns]")
    vis = rds + np.timedelta64(45, "D")
    par_t = {pd.Timestamp(r): g for r, g in top.groupby("rdate")}
    out = {}
    for a, d in enumerate(pd.DatetimeIndex(p.meta["dates_decision"]).values):
        q = int(np.searchsorted(vis, d, side="right") - 1)
        if q < 0 or (d - rds[q]) > np.timedelta64(200, "D"):
            continue
        g = par_t[pd.Timestamp(rds[q])]
        out[a] = {int(k): noms[int(x)] for k, x in zip(g["rang"], g["gerant"])}
    return out


def performance(p):
    """Série mensuelle hors échantillon : indice S&P 500 (rendement total) et excédent net du scoreur (moyenne des
    graines), par variante ; résumé par période. Aucun mois de test (le fichier n'en contient pas)."""
    f = chemin("resultats", "verification", "evaluation_walk_forward_mois.csv")
    if not os.path.exists(f):
        return None
    e = pd.read_csv(f)
    moy = e.groupby(["variante", "mois", "periode"], as_index=False)["excedent"].mean()
    lignes = []
    for m_, g in moy.groupby("mois"):
        dec = str(pd.Period(m_, "M") - 1)
        b = float(p.bench[p.indice_mois(dec)]) if dec in set(p.meta["mois"]) else float("nan")
        lig = {"mois": m_, "periode": g["periode"].iloc[0], "indice": round(b, 6) if np.isfinite(b) else None}
        for v, x in zip(g["variante"], g["excedent"]):
            lig[v] = round(float(x), 6)
        lignes.append(lig)
    r = pd.read_csv(chemin("resultats", "verification", "evaluation_walk_forward.csv"))
    cols_r = [c for c in ("excedent_an", "ir", "ic", "t_ic") if c in r.columns]
    res = r.groupby(["variante", "periode"], as_index=False)[cols_r + ["mois"]].mean()
    # date du calcul et du panneau utilisé : la courbe peut précéder la dernière reconstruction du panneau
    from datetime import datetime
    calc = datetime.fromtimestamp(os.path.getmtime(f))
    pan = datetime.fromtimestamp(os.path.getmtime(chemin("donnees", "derive", "panneau.npz")))
    return {"serie": lignes, "variantes": sorted(e["variante"].unique()), "resume": res.round(4).to_dict("records"),
            "graines": int(e["graine"].nunique()), "calcule_le": calc.strftime("%d/%m/%Y %H:%M"),
            "panneau_le": pan.strftime("%d/%m/%Y %H:%M"), "perime": bool(pan > calc)}


def disposer(G, init, n):
    """Disposition « force » ; partir de la disposition du mois précédent garde le graphe stable d'un mois à l'autre."""
    if init and len(init) >= 0.5 * n:
        return nx.spring_layout(G, pos=init, seed=4, k=1.4 / np.sqrt(max(n, 1)), iterations=25, weight="weight")
    return nx.spring_layout(G, seed=4, k=1.4 / np.sqrt(max(n, 1)), iterations=80, weight="weight")


def main(seulement=None):
    global REL
    p = Panneau(sans=[])
    rels = p.meta.get("relations", [])
    REL = [LIBELLES.get(r, r) for r in rels]
    t = np.array(p.meta["tickers"])
    noms = noms_societes(t)
    ff = noms_ff49()
    cols = p.colonnes
    groupes_cols = [groupe_colonne(c) for c in cols]
    from ig.donnees.unites import unite
    pb_ = chemin("donnees", "derive", "panneau_brut.npz")
    Xb = np.load(pb_)["Xb"] if os.path.exists(pb_) else None
    doc = pd.read_csv(chemin("donnees", "brut", "osap", "SignalDoc.csv"))
    doc_osap = dict(zip(doc["Acronym"], doc["LongDescription"].fillna("").astype(str)))
    unites = [list(unite(c, doc_osap)) for c in cols]
    from ig.donnees.unites import SOURCES, SOURCES_RELATIONS, FORMATS, source
    osap_det = doc_osap_detaille(doc)
    p_ac = chemin("donnees", "derive", "actionnaires_paires.parquet")
    pa = pd.read_parquet(p_ac) if os.path.exists(p_ac) else None
    ac = p.meta.get("actionnaires_communs", {})
    fin = p.meta.get("fin_autorisee", "2022-12")
    fin_export = p.meta["mois"][-1] if AVEC_TEST else fin
    mois = [m for m in p.meta["mois"] if PREMIER_MOIS <= m <= fin_export and p.dispo[p.indice_mois(m)].any()]
    if seulement:
        mois = [m for m in mois if m in seulement]
    mois_test = [m for m in mois if m > fin]
    dossier = chemin("resultats", "verification", "explorateur_mois")
    os.makedirs(dossier, exist_ok=True)
    # entités annexes : noms
    na_noms = p.meta.get("noms_annexes", {})
    Zs = {x: getattr(p, "Z_" + x, None) for x in ORDRE_ANNEXES}
    Ws = {x: getattr(p, "W_" + x, None) for x in ORDRE_ANNEXES}
    types = [x for x in ORDRE_ANNEXES if Zs[x] is not None and Ws[x] is not None]
    fonds_noms = noms_fonds_par_mois(p) if "fonds" in types else {}
    fixes = {"etat": [NOMS_ETAT.get(x, x) for x in na_noms.get("etat", [])],
             "banque": [joli_nom(x) for x in na_noms.get("banque", [])],
             "region": [NOMS_REGIONS.get(x, x) for x in na_noms.get("region", [])],
             "facteur": [NOMS_FACTEURS.get(x, x) for x in na_noms.get("facteur", [])],
             "theme": [nom_theme(x) for x in na_noms.get("theme", [])],
             "secteur": [ff.get(k, "secteur %d" % (k + 1)) for k in range(49)]}
    out = {"colonnes": cols, "groupes_colonnes": groupes_cols, "relations": REL, "liste_mois": mois,
           "debut_complet": DEBUT_COMPLET, "fin_validation": fin,
           "ac_defaut": {"k": int(ac.get("k", 5)), "avec_indiciels": bool(ac.get("avec_indiciels", False))},
           "annexes": {x: {"libelle": ANNEXES_DEF[x][0], "etat": ANNEXES_DEF[x][1], "lien": ANNEXES_DEF[x][2]}
                       for x in types},
           "ordre_annexes": types}
    pos_prec = {}
    taille = 0
    for m in mois:
        a = p.indice_mois(m)
        idx = np.where(p.dispo[a])[0]
        pos_de = {int(i): k for k, i in enumerate(idx)}
        aretes = []
        G = nx.Graph()
        G.add_nodes_from(range(len(idx)))
        vo = p.voisins[a] if p.voisins.ndim == 4 else p.voisins[a][:, None, :]
        pw = getattr(p, "poids_v_brut", p.poids_v)
        pv = pw[a] if pw.ndim == 4 else pw[a][:, None, :]
        vus = set()
        for r in range(min(vo.shape[1], len(REL) - 1)):
            for i in idx:
                for kk in range(vo.shape[2]):
                    j = int(vo[i, r, kk])
                    if j < 0 or j not in pos_de or j == i:
                        continue
                    cle = (r, min(i, j), max(i, j))
                    if cle in vus:
                        continue
                    vus.add(cle)
                    w = float(pv[i, r, kk])
                    rg = float(p.poids_v[a][i, r, kk]) if p.poids_v.ndim == 4 else w
                    at = [round(float(x), 3) for x in p.attr_v[a][i, r, kk]] if hasattr(p, "attr_v") else [0] * 5
                    aretes.append([pos_de[int(i)], pos_de[j], r, round(w, 4), round(rg, 3)] + at)
                    G.add_edge(pos_de[int(i)], pos_de[j], weight=1.0 + (r == 0))
        sect = p.secteur[a] if p.secteur.ndim >= 2 else p.secteur
        sect_s = sect[:, 0] if sect.ndim == 2 else sect
        ville_s = sect[:, 1] if sect.ndim == 2 and sect.shape[1] > 1 else np.full(p.N, -1)
        premier = {}
        for k, i in enumerate(idx):
            s_ = int(sect_s[i])
            if s_ >= 0:
                if s_ in premier:
                    G.add_edge(k, premier[s_], weight=0.3)
                else:
                    premier[s_] = k
        # départ : positions du mois précédent ; un nouveau membre part près du premier membre de son secteur
        init = {}
        for k, i in enumerate(idx):
            if int(i) in pos_prec:
                init[k] = pos_prec[int(i)]
        for k, i in enumerate(idx):
            if k not in init:
                s_ = int(sect_s[i])
                base = init.get(premier.get(s_, -1), np.zeros(2))
                init[k] = np.asarray(base) + np.random.default_rng(int(i)).normal(0, 0.05, 2)
        pos = disposer(G, init if pos_prec else None, len(idx))
        xy = np.array([pos[k] for k in range(len(idx))])
        c0 = xy.mean(0)
        ech = np.percentile(np.linalg.norm(xy - c0, axis=1), 98) or 1.0
        xy = (xy - c0) / ech                                          # membres dans le disque de rayon ~1
        pos_prec = {int(i): pos[k] for k, i in enumerate(idx)}
        X = p.X[a]
        noeuds = []
        for k, i in enumerate(idx):
            vals = np.clip(np.round((X[i] + 0.5) * 100), 0, 100).astype(int).tolist()
            bruts = None
            if Xb is not None and Xb.shape[-1] == len(cols):
                bruts = [None if not np.isfinite(v) else float("%.4g" % v) for v in Xb[a, i]]
            sym_m = p.meta.get("symbole_du_mois", {}).get(m, {}).get(str(int(i)))
            t_aff = sym_m or re.sub(r"^[TFK]:", "", t[i])
            noeuds.append({"t": t_aff, "radie": t[i][:2] in ("T:", "F:", "K:"), "nom": joli_nom(noms[t[i]]),
                           "x": round(float(xy[k, 0]), 4), "y": round(float(xy[k, 1]), 4),
                           "w": round(float(p.w_idx[a, i]), 6), "s": int(sect_s[i]),
                           "v": int(ville_s[i]), "f": vals, "b": bruts})
        # entités annexes : couronne autour des membres, un arc par type (taille ∝ nombre d'entités actives)
        annexes = []
        blocs = []
        for x in types:
            Z, W = Zs[x][a], Ws[x][a].astype(np.float32)
            K = Z.shape[0]
            if x == "fonds":
                nm = fonds_noms.get(a, {})
                actifs = [k for k in range(K) if k in nm]
                libs = {k: joli_nom(nm[k]) for k in actifs}
            else:
                lst = fixes.get(x, [])
                actifs = [k for k in range(K) if np.abs(W[idx, k]).sum() > 0 or np.abs(Z[k]).sum() > 0]
                libs = {k: (lst[k] if k < len(lst) else "%s %d" % (x, k + 1)) for k in actifs}
            if actifs:
                blocs.append((x, actifs, libs, Z, W))
        tot = sum(len(b[1]) for b in blocs) + 2 * len(blocs)
        ang = 0.0
        for x, actifs, libs, Z, W in blocs:
            pas = 2 * np.pi / max(tot, 1)
            ang += pas                                                 # espace entre deux types
            for k in actifs:
                col = W[idx, k]
                nz = np.where(np.abs(col) > 1e-6)[0]
                nz = nz[np.argsort(-np.abs(col[nz]))][:K_ANNEXE]
                annexes.append({"type": x, "k": int(k), "nom": libs[k],
                                "x": round(float(1.32 * np.cos(ang)), 4), "y": round(float(1.32 * np.sin(ang)), 4),
                                "z": [round(float(v), 4) for v in Z[k]],
                                "l": [[int(j), round(float(col[j]), 4)] for j in nz]})
                ang += pas
            ang += pas
        ctxn = p.meta.get("ctx", [])
        regimes = {n_: round(float(p.ctx[a][k_]), 3) for k_, n_ in enumerate(ctxn) if n_.startswith("regime_")}
        couv = {REL[q]: round(float((p.voisins[a][idx, q, 0] >= 0).mean()), 3) for q in range(min(p.voisins.shape[2], len(REL)))}
        rempli = round(float(np.isfinite(Xb[a][idx]).mean()), 3) if Xb is not None else None
        donnees = {"couverture": couv, "rempli": rempli, "noeuds": noeuds, "aretes": aretes, "ac": candidats_actionnaires(pa, m, idx, pos_de),
                   "annexes": annexes, "regimes": regimes, "date_decision": p.meta["dates_decision"][a]}
        brut = json.dumps(donnees, ensure_ascii=False, separators=(",", ":")).encode()
        b64 = base64.b64encode(gzip.compress(brut, 9)).decode()
        with open(os.path.join(dossier, m + ".js"), "w") as fh:
            fh.write('chargerMoisDonnees("%s","%s");\n' % (m, b64))
        taille += len(b64)
        print("  %s : %d membres, %d arêtes, %d entités annexes, %d Ko" % (
            m, len(noeuds), len(aretes), len(annexes), len(b64) // 1024), flush=True)
    out["unites"] = unites
    out["sources"] = SOURCES
    out["src_cols"] = [source(c) for c in cols]
    out["src_rel"] = [SOURCES_RELATIONS.get(r, []) for r in rels]
    out["formats"] = FORMATS
    out["groupes_expl"] = GROUPES_EXPL
    out["osap_doc"] = {c[5:]: osap_det[c[5:]] for c in cols if c.startswith("osap_") and c[5:] in osap_det}
    out["secteurs"] = {str(k): v for k, v in ff.items()}
    out["villes"] = {k: jolie_ville(v) for k, v in p.meta.get("villes", {}).items()}
    out["perf"] = performance(p)
    out["meta"] = {"n_entites": int(p.N), "couverture_aretes": p.meta.get("couverture_aretes"),
                   "groupes": p.meta.get("groupes"), "relations": rels, "colonnes": len(cols)}
    if mois_test:
        from datetime import datetime, timezone
        with open(chemin("resultats", "journal_test.jsonl"), "a") as fh:
            fh.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(), "script": "exporter_explorateur.py",
                                 "usage": "affichage du graphe (membres, liens, attributs connus à la décision) ; "
                                          "aucun rendement, aucune évaluation", "mois": [mois_test[0], mois_test[-1]], "n_mois": len(mois_test),
                                 "decision": "utilisateur, 29/11/2026 (« Oui, graphe seulement »)"}, ensure_ascii=False) + "\n")
    s = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    gab = open(chemin("resultats", "verification", "explorateur_gabarit.html"), encoding="utf-8").read()
    open(chemin("resultats", "verification", "explorateur.html"), "w", encoding="utf-8").write(
        gab.replace("__DONNEES__", s.replace("</", "<\\/")))
    print("%d mois exportés ; page %d Ko ; mois %d Mo au total" % (len(mois), len(s) // 1024, taille // 2 ** 20))


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
