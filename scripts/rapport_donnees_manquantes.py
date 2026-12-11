"""Plan détaillé des données manquantes 2009 → 2023 (PDF) : resultats/verification/plan_donnees_manquantes.pdf.

Chiffres calculés sur le panneau courant (donnees/derive/panneau*.npz, absences_membres.csv) par
scratchpad/stats_manquants.py → JSON passé en argument ; page HTML imprimée en PDF par Chrome sans fenêtre.
Usage : python scripts/rapport_donnees_manquantes.py stats.json
"""
import html
import json
import os
import subprocess
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

E = html.escape
PER = ["2009-01 → 2010-05", "2010-06 → 2014", "2015 → 2019", "2020 → 2022", "2023 (graphe)"]

# cause et action, attribut par attribut (les plus vides) — S = structurel (rien à combler), R = règle / norme
# récente, X = extraction à améliorer, P = source payante, C = correction en cours
CAUSES = {
    "depots_actifs": ("S", "Banques seulement (dépôts / actifs) : vide pour les autres sociétés, normal.", "—"),
    "pertes_latentes_fonds_propres": ("S", "Sociétés détenant un portefeuille de titres (banques, assureurs).", "—"),
    "engagements_achat_ca": ("X", "Note « Purchase obligations » balisée en XBRL par une minorité ; souvent en tableau texte.", "Fino1 : lecture du tableau des obligations contractuelles (10-K, Item 7)."),
    "part_non_annulable": ("X", "Idem engagements d'achat.", "Idem (même lecture Fino1)."),
    "carnet_ca": ("R", "Carnet (« remaining performance obligations ») obligatoire depuis ASC 606 (2018).", "—"),
    "loyers_ca": ("R", "Dettes de location au bilan depuis ASC 842 (2019).", "—"),
    "vad_part_capital": ("R", "Positions à découvert FINRA publiques depuis fin 2017.", "Option : FINRA historique (payant) ; sinon rien."),
    "jours_couverture_vad": ("R", "Idem.", "Idem."),
    "part_ca_ameriques_hors_usa": ("S", "Publié seulement si la société ventile ses ventes par région.", "Option Fino1 : notes géographiques en texte."),
    "part_ca_asie": ("S", "Idem.", "Idem."),
    "part_ca_europe": ("S", "Idem.", "Idem."),
    "part_ca_hors_usa": ("S", "Idem (une partie des sociétés est purement domestique).", "Idem."),
    "concentration_clients": ("S", "Seules les sociétés ayant un client ≥ 10 % le publient.", "D1 : clients nommés dans le texte des 10-K (Fino1)."),
    "credit_disponible_actifs": ("X", "Ligne de crédit non tirée : balise peu utilisée.", "Fino1 sur la note « Debt » (option)."),
    "decote_somme_parties": ("S", "Exige ≥ 2 segments d'activité à résultat positif ; mono-activités exclues.", "—"),
    "dispersion_marges_segments": ("S", "Idem (≥ 2 segments).", "—"),
    "couverture_taux_dette": ("S", "Sociétés sans dérivés de taux : vide normal.", "—"),
    "couverture_change_ca": ("S", "Sociétés sans dérivés de change.", "—"),
    "publicite_ca": ("S", "Publicité publiée si significative.", "—"),
    "revenus_differes_ca": ("S", "Revenus différés absents de nombreux secteurs.", "—"),
    "age_entreprise": ("S", "Base de Jay Ritter : IPO depuis 1975 seulement.", "Option : date de fondation (Wikipedia / 10-K) par Fino1."),
    "mois_depuis_ipo": ("S", "Idem.", "Idem."),
    "ipo_capital_risque": ("S", "Idem.", "—"),
    "ipo_double_classe": ("S", "Idem.", "—"),
    "stabilite_marge": ("S", "Dépend de la marge brute (non publiée par les services).", "—"),
    "restructuration_ca": ("S", "Charges de restructuration seulement si elles existent.", "—"),
    "part_dette_taux_variable": ("X", "Détail des instruments de dette balisé par une partie des sociétés.", "Fino1 sur la note « Debt » (option)."),
    "sga_ca": ("C", "SG&A non publié sous ce nom (G&A seuls : 2 273 sociétés-années).", "Repli « General and Administrative » ajouté (reconstruction en cours)."),
    "banques_preteuses": ("X", "Banques nommées seulement dans une partie des accords de crédit.", "Fino1 : exhibits 10.x des accords de crédit (option)."),
    "nb_segments": ("S", "Sociétés mono-segment : non publié.", "—"),
    "concentration_segments": ("S", "Idem.", "—"),
    "stocks_actifs": ("S", "Pas de stocks dans les services et la finance.", "—"),
    "marge_brute": ("S", "Non publiée par les services ; recalculée par CA − coût des ventes quand c'est possible.", "—"),
    "gp_actifs": ("S", "Idem.", "—"),
    "score_lbo": ("S", "Exige un EBITDA positif.", "—"),
    "articles_1m": ("S", "Presse FNSPID : couverture partielle des sociétés, arrêt en 2024-01.", "—"),
    "attention_anormale": ("S", "Idem.", "—"),
    "couverture_interets": ("C", "Charges d'intérêts non balisées (17 %).", "Repli « intérêts payés » ajouté (reconstruction en cours)."),
    "dette_a_refinancer_24m": ("X", "Échéancier de la dette balisé partiellement.", "—"),
    "bm_tnic": ("S", "Exige ≥ 3 concurrents TNIC disponibles et le ratio de base.", "—"),
    "ep_tnic": ("S", "Idem.", "—"), "sp_tnic": ("S", "Idem.", "—"), "marge_op_tnic": ("S", "Idem.", "—"),
    "croissance_ca_tnic": ("S", "Idem.", "—"),
    "ppi_croissance_12m": ("S", "Pas d'indice PPI pour la banque, les logiciels et certains services.", "—"),
    "ppi_pression_prix": ("S", "Hérite des trous du PPI et de QCEW.", "—"),
    "ftd_valeur_cap": ("R", "Publication SEC depuis 2009-07.", "—"), "ftd_anormal": ("R", "Idem (12 mois d'historique).", "—"),
    "qcew_croissance_salaire": ("S", "Secteur NAICS déduit du code SIC (règles par division) ; QCEW nationale, privé.", "—"),
    "qcew_croissance_emploi": ("S", "Secteur NAICS déduit du code SIC (règles par division) ; QCEW nationale, privé.", "—"),
    "qcew_pression_salariale": ("C", "Produit de la croissance des salaires du secteur et des effectifs par M$ de CA : hérite des trous des effectifs.", "E22 (effectifs)."),
    "effectifs_par_mdollar": ("C", "Effectifs extraits du texte : 2012-2018 incomplets, sous-totaux retirés.", "Extraction v3 + complément 2012-2018 en cours."),
    "roic": ("S", "Banques et assureurs : pas de résultat opérationnel.", "—"),
    "croissance_implicite": ("S", "Exige un FCF positif.", "—"),
    "dette_nette_ebitda": ("S", "EBITDA ≤ 0 (drapeau) ou banques.", "—"),
    "conversion_fcf": ("S", "Idem.", "—"),
    "depreciations_actifs": ("S", "Dépréciations seulement si elles existent.", "—"),
    "non_monetaire": ("S", "Banques et assureurs.", "—"),
    "marge_op": ("S", "Banques et assureurs.", "—"),
    "bfr_ca": ("S", "Banques et assureurs.", "—"),
    "beta_ventes_pib": ("R", "Exige 12 trimestres de CA XBRL (à partir de 2012).", "—"),
    "expo_conditions_fin": ("R", "Millésimes ALFRED de l'indice NFCI depuis 2011 + 24 mois.", "—"),
    "contrats_federaux_ca": ("S", "Contrats fédéraux USAspending depuis l'exercice 2008 (+ 8 trimestres).", "E2 : archives FPDS avant 2008 (accessibilité à vérifier)."),
    "rendement_dividende": ("S", "Sociétés sans dividende.", "—"),
}
LIB_CAUSE = {"S": "structurel", "R": "norme / source récente", "X": "extraction à améliorer", "P": "source payante",
             "C": "correction en cours"}
LIENS = {
    "correlation": ("Cours quotidiens", "complet", "—"),
    "tnic": ("TNIC (Hoberg-Phillips), arrêt en 2023", "sociétés sans 10-K comparable", "—"),
    "brevets": ("KPSS (≥ 20 brevets en 5 ans)", "sociétés sans brevets (banques, distribution) : normal", "—"),
    "clients": ("Notes SEC, clients ≥ 10 % du CA ; aucun avant 2009", "seuls les gros clients sont déclarés ; avant 2009 : Compustat Segments (payant)", "D1 Fino1 (10-K texte) : × 2-3 attendu"),
    "fournisseurs": ("Sens inverse des clients", "idem", "D1 Fino1 + « sole source supplier »"),
    "contrats": ("8-K 1.01 depuis 2004-08", "accords importants entre deux membres seulement : rares par nature", "—"),
    "amont_vtnic": ("VTNIC (probabilité verticale)", "sociétés hors base", "—"),
    "aval_vtnic": ("VTNIC", "idem", "—"),
    "dirigeants_communs": ("Formulaires 3/4/5 depuis 2006 (+ 24 mois)", "avant 2008 : formulaires bruts non lus", "E1 : formulaires 4 2003-2005 (gratuit)"),
    "evenements": ("8-K fusion / cession entre membres", "rare par nature ; demi-vie d'un mois", "—"),
    "co_mentions": ("Presse FNSPID 2009 → 2024-01", "faible en 2009 (début de la base), arrêt 2024", "aucune source gratuite équivalente"),
    "actionnaires_communs": ("13F (BCS + SEC)", "complet", "—"),
}
ANN = {"etat": ("USAspending depuis l'exercice 2008", "seules les sociétés ayant des contrats fédéraux (≈ 25 %) : normal ; 2009 peu couvert", "E2"),
       "banque": ("Banques nommées comme prêteuses (Notes, 8-K)", "accords de crédit sans banque nommée", "Fino1 exhibits 10.x (option)"),
       "region": ("CA par région + marchés + GPR + WEO", "complet (lien = 1 pour les États-Unis à défaut)", "—"),
       "fonds": ("100 plus gros gérants 13F", "complet", "—"),
       "facteur": ("Bêtas aux 33 facteurs", "complet", "—"), "theme": ("Bêtas aux 23 thèmes", "complet", "—"),
       "secteur": ("FF49 daté", "complet", "—")}
CAUSES_ABS = {
    "aucune_serie_de_cours": ("Aucune série de cours journaliers : sociétés rachetées 2009-2015 absentes des jeux Kaggle (figés en 2016-2018) ; derniers mois avant rachat en 2018-2019.", "CRSP / Norgate / EODHD (payants) ; aucune source gratuite connue."),
    "capitalisation_impossible": ("Cours présent mais pas de nombre d'actions SEC utilisable à la date (ou cours non nominal).", "À diagnostiquer société par société (WestRock, Frontier, CCE, DNB, WELL, AIV, KDP…) : actions SEC, CIK, rapport 13F."),
    "classe_fusionnee": ("Deuxième classe d'actions fusionnée dans l'entité principale (Google A/C, Fox A/B, News Corp A/B).", "Rien : ce n'est pas un manque (la société est présente une fois)."),
    "cours_pas_encore_valide": ("Série de cours rejetée par le contrôle (homonyme ou réutilisation du symbole) sur la période.", "À diagnostiquer : FOXA (123 mois), ARNC (95), NE (56), FOX (43)."),
    "cours_manquant_a_la_decision": ("Série qui s'arrête avant la sortie de l'indice (jeux Kaggle figés en 2017-2018).", "Payant (derniers mois 2018-2019 de SunTrust, CBS, Anadarko, DuPont, Dow, Staples…)."),
    "pas_de_cik": ("Pas d'identifiant SEC : pas de comptes.", "CA corrigé (reconstruction en cours) ; Signature Bank (FDIC) : impossible ; CA-201811 : doublon de CA."),
}


LIB_ABS = {"aucune_serie_de_cours": "aucune série de cours", "capitalisation_impossible": "capitalisation impossible",
           "classe_fusionnee": "classe d'actions fusionnée", "cours_pas_encore_valide": "cours pas encore validé",
           "cours_manquant_a_la_decision": "cours manquant à la décision", "pas_de_cik": "pas de CIK"}


def lib(k):
    return LIB_ABS.get(k, k.replace("_", " "))


def tableau(entetes, lignes, classe=""):
    h = "<table class='%s'><thead><tr>%s</tr></thead><tbody>" % (classe, "".join("<th>%s</th>" % E(x) for x in entetes))
    for l in lignes:
        h += "<tr>%s</tr>" % "".join("<td>%s</td>" % (x if isinstance(x, str) and x.startswith("<") else E(str(x))) for x in l)
    return h + "</tbody></table>"


def pct(x):
    return "%.1f %%" % x


def main(f):
    d = json.load(open(f))
    A = d["absences"]
    tot = A["dispo"] + A["absents"]
    fus = A["causes"].get("classe_fusionnee", 0)
    s = []
    s.append("<h1>Données manquantes 2009 → 2023 : état détaillé et plan pour les combler</h1>")
    s.append("<p class='sous'>invest_graphe · %s · panneau courant (avant la reconstruction en cours, qui intègre les "
             "corrections du 29/11 : chiffre d'affaires sectoriel, effectifs v3, CIK, liens de la période du dépôt). "
             "Membres du S&amp;P 500, mois de décision 2009-01 → 2023-12 ; 2023 = période de test, graphe seulement.</p>"
             % date.today().strftime("%d/%m/%Y"))
    # 1. synthèse
    s.append("<h2>1. Synthèse</h2>")
    s.append(tableau(["Mesure", "Valeur", "Commentaire"], [
        ["Membres-mois de l'indice", "%d" % tot, "%d mois de décision" % d["n_mois"]],
        ["Membres absents du panneau", "%d (%s)" % (A["absents"], pct(100 * A["absents"] / tot)),
         "dont %d classes d'actions fusionnées (pas un vrai manque) → %s réellement absents" % (fus, pct(100 * (A["absents"] - fus) / tot))],
        ["Attributs vides (membres présents)", pct(d["global_attr_vide"]),
         "%d attributs hors drapeaux ; la majorité des vides est STRUCTURELLE (banques sans marge brute, sociétés sans dividende…)" % len(d["attributs"])],
        ["Liens les plus clairsemés", "clients 6 %, fournisseurs 4 %, contrats 6 %, événements 2 %", "rares par nature (seuils de déclaration) ; D1 Fino1 attendu ×2-3 sur les clients"],
    ]))
    s.append("<p>Lecture : <b>structurel</b> = la donnée n'existe pas pour cette société (rien à combler) ; <b>norme / source récente</b> = la "
             "donnée n'existe qu'à partir d'une date (le modèle le sait par ses indicateurs de régime) ; <b>extraction à améliorer</b> = la donnée "
             "existe dans les documents mais n'est pas encore lue ; <b>correction en cours</b> = défaut trouvé lors de l'audit du 29/11, corrigé "
             "dans la reconstruction en cours ; <b>payant</b> = seule une base payante la fournit.</p>")
    # 2. membres absents
    s.append("<h2>2. Membres absents du panneau</h2>")
    s.append(tableau(["Période", "Membres-mois disponibles", "Absents", "Taux", "Causes"],
                     [[p["p"], p["dispo"], p["abs"], pct(100 * p["abs"] / max(1, p["dispo"] + p["abs"])),
                       ", ".join("%s %d" % (lib(k), v) for k, v in p["causes"].items())] for p in A["par_periode"]], "petit"))
    s.append(tableau(["Cause", "Membres-mois", "Explication", "Ce qu'il faudrait"],
                     [[lib(k), v] + list(CAUSES_ABS.get(k, ("", ""))) for k, v in A["causes"].items()]))
    s.append("<h3>Les 30 sociétés sans aucune série de cours (les plus longues absences)</h3>")
    s.append(tableau(["Symbole", "Société", "Absente de", "à", "Mois"],
                     [[x["s"], x["nom"] if not x["nom"].lower().startswith("t:") else "(nom non retrouvé)", x["de"], x["a"], x["n"]]
                      for x in d["top_sans_cours"]], "petit"))
    s.append("<p class='note'>Toutes ces sociétés ont été rachetées ou ont fusionné avant 2016-2018 : elles manquent des jeux Kaggle déjà intégrés "
             "(Huge Stock Market, S&amp;P 500 5 ans, NYSE dgawlik) et n'ont pas de série gratuite connue. Le nom « Paneltech… » affiché pour "
             "CB-201601 est faux (c'est l'ancienne Chubb Corp) : nom à vérifier (pas de case correspondante dans plan/10 au 09/12/2026).</p>")
    s.append("<h3>Autres causes, par société (à diagnostiquer)</h3>")
    s.append(tableau(["Cause", "Symbole", "Membres-mois"], [[lib(x["c"]), x["s"], x["n"]] for x in d["top_autres"]], "petit"))
    # 3. attributs
    s.append("<h2>3. Attributs vides, par famille</h2>")
    s.append(tableau(["Famille", "Attributs", "Vides (moyenne)"], [[x["fam"], x["n"], pct(x["vide"])] for x in d["familles"]], "petit"))
    s.append("<h3>Les 52 attributs les plus vides : cause et action</h3>")
    lig = []
    for x in sorted(d["attributs"], key=lambda x: -x["vide"])[:52]:
        c = CAUSES.get(x["c"], ("?", "", ""))
        lig.append([x["c"], pct(x["vide"]), x["premier"] or "—", " · ".join("%.0f" % v for v in x["per"]),
                    LIB_CAUSE.get(c[0], "à examiner"), c[1], c[2]])
    s.append(tableau(["Attribut", "Vide 2009-23", "Rempli dès", "Vide par période (%) " + " / ".join(["09-10", "10-14", "15-19", "20-22", "23"]),
                      "Type", "Cause", "Action"], lig, "petit"))
    # 4. liens
    s.append("<h2>4. Liens : part des membres-mois ayant au moins un voisin</h2>")
    s.append(tableau(["Lien"] + PER + ["Source", "Pourquoi des trous", "Action"],
                     [[x["r"]] + ["%.0f %%" % v for v in x["per"]] + list(LIENS.get(x["r"], ("", "", ""))) for x in d["liens"]], "petit"))
    s.append("<h2>5. Entités annexes : part des membres reliés</h2>")
    s.append(tableau(["Entité"] + PER + ["Source", "Pourquoi des trous", "Action"],
                     [[x["k"]] + ["%.0f %%" % v for v in x["per"]] + list(ANN.get(x["k"], ("", "", ""))) for x in d["annexes"]], "petit"))
    # 6. plan
    s.append("<h2>6. Plan d'action détaillé (ordre recommandé)</h2>")
    plan = [
        ["A1-A5", "Terminer la chaîne en cours : effectifs v3 + complément 2012-2018, reconstruction depuis les comptes SEC (CA sectoriel, replis SG&amp;A / intérêts / capex / trésorerie, CIK, liens de la période du dépôt, clients &lt; 5 % retirés, villes), audit, tests, export", "effectifs : vides 2012-2018 ↓ ; sga_ca, couverture_interets ↓ ; Valero, Tesoro, CA Inc complets", "gratuit, en cours", "Claude", "2-3 h"],
        ["A6", "Diagnostiquer « capitalisation impossible » (WestRock 101, Frontier 98, CCE, DNB, WELL, AIV, KDP) et « cours pas encore validé » (FOXA 123, ARNC 95, NE 56, FOX 43)", "jusqu'à ≈ 900 membres-mois", "gratuit", "Claude", "½ journée"],
        ["A7", "Corriger les noms affichés faux (CB-201601 → Chubb Corp) : contrôle de tous les noms de radiés contre la liste Wikipedia des sorties", "affichage", "gratuit", "Claude", "1 h"],
        ["B", "Vérification MANUELLE des 20 corrections (plan/10, section B) sur le panneau reconstruit", "confiance", "gratuit", "Claude", "½ journée"],
        ["C", "Nouvel échantillon manuel : 10 % des nœuds, 10 périodes, 15 types de données vérifiés à la source (plan/10, section C)", "taux d'erreur mesuré", "gratuit", "Claude", "2-3 jours"],
        ["D1", "Fino1 : clients et fournisseurs cités dans le texte des 10-K (2009-2023), citation vérifiée", "liens clients ×2-3 (6 % → 12-18 %)", "gratuit (nuit de calcul)", "Claude", "10-20 h"],
        ["D2-D4", "Vérification manuelle de Fino1 : 50 liens, 30 contrats, 50 segments", "taux d'erreur Fino1", "gratuit", "Claude", "1 journée"],
        ["D5 (option)", "Fino1 : engagements d'achat, lignes de crédit, dette à taux variable, banques prêteuses (tableaux et exhibits)", "engagements_achat_ca, credit_disponible, banques ↓ de 10-20 pts", "gratuit", "Claude", "1-2 nuits"],
        ["E1", "Formulaires 4 bruts 2003-2005 → dirigeants communs avant 2008", "dirigeants 2009 : 91 % → ≈ 95 %", "gratuit", "Claude", "quelques heures"],
        ["E2", "Archives FPDS avant l'exercice 2008 → État 2009", "État 2009 : 5 % → ≈ 25 %", "gratuit si accessible", "Claude", "à vérifier"],
        ["E3 (option)", "WEOhistorical.xlsx → Régions 1999-2006", "affichage seulement", "gratuit", "utilisateur (téléchargement)", "—"],
        ["P1", "Cours des sociétés rachetées 2009-2015 et derniers mois 2018-2019 (≈ 3 500 membres-mois)", "membres absents 5,9 % → ≈ 2 %", "PAYANT : CRSP (WRDS), Norgate, EODHD", "utilisateur (accès)", "—"],
        ["P2", "Comptes et liens clients avant 2009-2010 (Compustat, Compustat Segments)", "attributs 2009-2010 : 27 % vides → ≈ 15 %", "PAYANT : WRDS", "utilisateur (accès)", "—"],
        ["P3", "Analystes en commun (I/B/E/S)", "nouvelle arête", "PAYANT", "utilisateur", "—"],
        ["F", "Réévaluation (walk-forward, ablation) puis entraînement du PPO", "mesure de l'apport", "gratuit (calcul)", "Claude, sur accord", "plusieurs heures"],
    ]
    s.append(tableau(["#", "Action", "Gain attendu", "Coût", "Qui", "Durée"], plan))
    s.append("<h2>7. Ce qui restera manquant même après le plan gratuit</h2>")
    s.append("<ul><li>≈ 3 500 membres-mois sans cours (rachats 2009-2015, fins 2018-2019) : CRSP / Norgate / EODHD.</li>"
             "<li>Comptes détaillés avant 2009-2010 (adoption progressive du XBRL) et liens clients avant 2009 : Compustat.</li>"
             "<li>Analystes en commun (I/B/E/S), flux réels des fonds (N-PORT, trop volumineux), droits de douane par entreprise.</li>"
             "<li>Concurrents TNIC après 2023, presse FNSPID après 2024-01 : bases non publiées.</li>"
             "<li>Les vides <b>structurels</b> (section 3) ne sont pas des manques : la donnée n'existe pas pour ces sociétés.</li></ul>")
    # annexe
    s.append("<h2>Annexe : tous les attributs (vide 2009-2023, du plus vide au plus complet)</h2>")
    s.append(tableau(["Attribut", "Famille", "Vide", "Rempli dès", "Définition"],
                     [[x["c"], x["fam"], pct(x["vide"]), x["premier"] or "—", x["def"]] for x in sorted(d["attributs"], key=lambda x: -x["vide"])],
                     "mini"))
    page = """<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Données manquantes 2009-2023</title><style>
@page { size: A4 landscape; margin: 12mm 11mm }
body { font: 10pt/1.38 "Helvetica Neue", Arial, sans-serif; color: #15191c }
h1 { font-size: 19pt; margin: 0 0 4px } h2 { font-size: 14pt; margin: 18px 0 6px; border-bottom: 2px solid #2a78d6; padding-bottom: 2px; page-break-after: avoid }
h3 { font-size: 11.5pt; margin: 12px 0 4px; page-break-after: avoid }
.sous { color: #4b545a; font-size: 9.5pt; margin: 0 0 10px } .note { color: #4b545a; font-size: 9pt }
table { border-collapse: collapse; width: 100%; margin: 4px 0 10px; page-break-inside: auto }
tr { page-break-inside: avoid } th { background: #e4ebf3; text-align: left; font-weight: 600 }
th, td { border: 1px solid #c9d1d6; padding: 3px 5px; vertical-align: top }
table.petit td, table.petit th { font-size: 8.6pt } table.mini td, table.mini th { font-size: 7.6pt; padding: 2px 4px }
ul { margin: 4px 0 8px 18px } li { margin: 2px 0 }
</style></head><body>""" + "".join(s) + "</body></html>"
    sortie = chemin("resultats", "verification", "plan_donnees_manquantes")
    open(sortie + ".html", "w", encoding="utf-8").write(page)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf=" + sortie + ".pdf",
                    "file://" + sortie + ".html"], check=True, stderr=subprocess.DEVNULL)
    print(sortie + ".pdf")


if __name__ == "__main__":
    main(sys.argv[1])
