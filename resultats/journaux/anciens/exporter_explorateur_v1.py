"""Exporte quelques mois du panneau vers l'explorateur interactif (resultats/verification/explorateur.html).

Pour chaque mois : les membres disponibles (nœuds), leurs attributs (rangs du mois convertis en centiles 0–100),
secteur FF49 et ville datés, poids dans l'indice ; les arêtes des relations (corrélation, concurrents TNIC,
brevets) avec leur poids, et les paires candidates « actionnaires communs » non filtrées (filtre réglé dans la page) ; une disposition calculée d'avance (force) pour que la page reste légère.
Aucune donnée de rendement n'est exportée (aucune lecture de la validation ni du test).
"""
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

MOIS = ["2010-12", "2013-06", "2016-12", "2019-12", "2022-06"]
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


def noms_ff49():
    """Noms des secteurs : FF49 (0–48) et, pour les petits secteurs regroupés, FF12 (100–111)."""
    out = {}
    for n_, dec, suff in [(49, 0, ""), (12, 100, " (grand secteur FF12 : secteur FF49 de moins de 10 membres)")]:
        z = zipfile.ZipFile(chemin("donnees", "brut", "french", "Siccodes%d.zip" % n_))
        txt = z.read(z.namelist()[0]).decode("latin-1")
        for ligne in txt.splitlines():
            m = re.match(r"^\s*(\d+)\s+(\S+)\s+(.+)$", ligne)
            if m and not re.match(r"^\s*\d{4}-\d{4}", ligne):
                out[dec + int(m.group(1)) - 1] = m.group(3).strip() + suff
    out.setdefault(111, "Other (grand secteur FF12)")
    return out


def noms_societes(tickers):
    """Nom lisible par entité : table SEC des tickers actuels ; radiés (T:, F:) : nom SEC retrouvé ; sinon nom SEC du
    CIK de l'univers (submissions)."""
    d = json.load(open(chemin("donnees", "brut", "sec", "company_tickers_exchange.json")))
    tk = pd.DataFrame(d["data"], columns=d["fields"])
    nom = {t.replace(".", "-"): n for t, n in zip(tk["ticker"], tk["name"])}
    s = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    for r in s.itertuples():
        n = r.nom_sec if isinstance(r.nom_sec, str) else r.nom_wiki
        if isinstance(n, str):
            nom["T:" + r.symbole] = n
            nom["F:" + r.symbole] = n
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet")).dropna(subset=["cik"])
    cik_de = dict(zip(u["symbole"].str.replace(".", "-"), u["cik"].astype(int)))
    cik_de.update({k: int(v) for k, v in zip(s["symbole"], s["cik"]) if pd.notna(v)})
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    noms_z = set(z.namelist())
    out = {}
    for t in tickers:
        if t in nom:
            out[t] = nom[t]
            continue
        c = cik_de.get(re.sub(r"^[TF]:", "", t))
        f = "CIK%010d.json" % c if c else None
        if f and f in noms_z:
            import orjson
            out[t] = orjson.loads(z.read(f)).get("name", t)
        else:
            out[t] = t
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


def main():
    global REL
    p = Panneau(sans=[])
    REL = [LIBELLES.get(r, r) for r in p.meta.get("relations", [])]
    t = np.array(p.meta["tickers"])
    noms = noms_societes(t)
    ff = noms_ff49()
    cols = p.colonnes
    groupes_cols = [groupe_colonne(c) for c in cols]
    # valeurs brutes (avant rang) et unités : l'affichage montre l'ordre de grandeur, pas seulement le rang du mois
    from ig.donnees.unites import unite
    pb_ = chemin("donnees", "derive", "panneau_brut.npz")
    Xb = np.load(pb_)["Xb"] if os.path.exists(pb_) else None
    doc = pd.read_csv(chemin("donnees", "brut", "osap", "SignalDoc.csv"))
    doc_osap = dict(zip(doc["Acronym"], doc["LongDescription"].fillna("").astype(str)))
    unites = [list(unite(c, doc_osap)) for c in cols]
    from ig.donnees.unites import SOURCES, SOURCES_RELATIONS, FORMATS, source
    osap_det = doc_osap_detaille(doc)
    villes = {}
    p_ac = chemin("donnees", "derive", "actionnaires_paires.parquet")
    pa = pd.read_parquet(p_ac) if os.path.exists(p_ac) else None
    ac = p.meta.get("actionnaires_communs", {})
    out = {"colonnes": cols, "groupes_colonnes": groupes_cols, "relations": REL, "mois": {},
           "ac_defaut": {"k": int(ac.get("k", 5)), "avec_indiciels": bool(ac.get("avec_indiciels", False))}}
    for m in MOIS:
        if m not in set(p.meta["mois"]):
            continue
        a = p.indice_mois(m)
        idx = np.where(p.dispo[a])[0]
        pos_de = {int(i): k for k, i in enumerate(idx)}
        aretes = []
        G = nx.Graph()
        G.add_nodes_from(range(len(idx)))
        vo = p.voisins[a] if p.voisins.ndim == 4 else p.voisins[a][:, None, :]
        pw = getattr(p, "poids_v_brut", p.poids_v)          # force brute à l'affichage (le modèle lit le rang)
        pv = pw[a] if pw.ndim == 4 else pw[a][:, None, :]
        vus = set()
        for r in range(min(vo.shape[1], len(REL) - 1)):      # actionnaires communs : candidats non filtrés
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
                    at = [round(float(x), 3) for x in p.attr_v[a][i, r, kk]] if hasattr(p, "attr_v") else [0, 0, 0]
                    aretes.append([pos_de[int(i)], pos_de[j], r, round(w, 4), round(rg, 3)] + at)
                    G.add_edge(pos_de[int(i)], pos_de[j], weight=1.0 + (r == 0))
        sect = p.secteur[a] if p.secteur.ndim >= 2 else p.secteur
        sect_s = sect[:, 0] if sect.ndim == 2 else sect
        ville_s = sect[:, 1] if sect.ndim == 2 and sect.shape[1] > 1 else np.full(p.N, -1)
        # cohésion de secteur pour la disposition : chaque nœud relié faiblement au premier membre de son secteur
        premier = {}
        for k, i in enumerate(idx):
            s_ = int(sect_s[i])
            if s_ >= 0:
                if s_ in premier:
                    G.add_edge(k, premier[s_], weight=0.3)
                else:
                    premier[s_] = k
        pos = nx.spring_layout(G, seed=4, k=1.4 / np.sqrt(max(len(idx), 1)), iterations=80, weight="weight")
        X = p.X[a]
        noeuds = []
        for k, i in enumerate(idx):
            vals = np.clip(np.round((X[i] + 0.5) * 100), 0, 100).astype(int).tolist()
            bruts = None
            if Xb is not None and Xb.shape[-1] == len(cols):
                bruts = [None if not np.isfinite(v) else float("%.4g" % v) for v in Xb[a, i]]
            sym_m = p.meta.get("symbole_du_mois", {}).get(m, {}).get(str(int(i)))
            t_aff = sym_m or re.sub(r"^[TF]:", "", t[i])
            noeuds.append({"t": t_aff, "radie": t[i][:2] in ("T:", "F:"), "nom": noms[t[i]],
                           "x": round(float(pos[k][0]), 4), "y": round(float(pos[k][1]), 4),
                           "w": round(float(p.w_idx[a, i]), 6), "s": int(sect_s[i]),
                           "v": int(ville_s[i]), "f": vals, "b": bruts})
        ctxn = p.meta.get("ctx", [])
        regimes = {n_: round(float(p.ctx[a][k_]), 3) for k_, n_ in enumerate(ctxn) if n_.startswith("regime_")}
        out["mois"][m] = {"noeuds": noeuds, "aretes": aretes, "ac": candidats_actionnaires(pa, m, idx, pos_de),
                          "regimes": regimes,
                          "date_decision": p.meta["dates_decision"][a]}
    out["unites"] = unites
    out["sources"] = SOURCES
    out["src_cols"] = [source(c) for c in cols]
    out["src_rel"] = [SOURCES_RELATIONS.get(r, []) for r in p.meta.get("relations", [])]
    out["formats"] = FORMATS
    out["groupes_expl"] = GROUPES_EXPL
    out["osap_doc"] = {c[5:]: osap_det[c[5:]] for c in cols if c.startswith("osap_") and c[5:] in osap_det}
    out["secteurs"] = {str(k): v for k, v in ff.items()}
    out["villes"] = p.meta.get("villes", {})
    out["meta"] = {"n_entites": int(p.N), "couverture_aretes": p.meta.get("couverture_aretes"),
                   "groupes": p.meta.get("groupes"), "relations": p.meta.get("relations")}
    s = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    gab = open(chemin("resultats", "verification", "explorateur_gabarit.html")).read()
    open(chemin("resultats", "verification", "explorateur.html"), "w").write(
        gab.replace("__DONNEES__", s.replace("</", "<\\/")))
    print("%d mois exportés, %d Ko" % (len(out["mois"]), len(s) // 1024))


if __name__ == "__main__":
    main()
