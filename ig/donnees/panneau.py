"""Panneau mensuel : univers, capitalisations, poids du S&P, rendements, sorties des outils, arêtes (09 §5.1).

Calendrier : la décision du mois m est prise à la clôture du dernier jour de bourse de m (d_m) ; elle est exécutée à
l'ouverture du premier jour de bourse suivant (e_m, DEC-40) et tenue jusqu'à l'ouverture e_{m+1}.
- ret[m, i] = o(e_{m+1}) / o(e_m) − 1 (ouvertures ajustées dividendes et splits) ; si le titre disparaît en cours de
  mois, sortie à la dernière clôture connue, puis liquidités sans rendement.
- bench[m] : même calcul sur ^SP500TR, ouverture = clôture de la veille × saut d'ouverture de SPY (DEC-72) ; cash[m] : taux ^IRX connu en d_m, mensualisé.
- les sorties des outils en m n'utilisent que des cours ≤ d_m et des dépôts SEC antérieurs à d_m.

Verrou du test : ret, bench et cash ne sont calculés que pour les mois de rendement autorisés (ig/periodes.py).

Écrit donnees/derive/panneau.npz et panneau_meta.json.
"""
from __future__ import annotations

import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

from ig import chemin
from ig.donnees import prix, sec
from ig.periodes import fin_autorisee

# -------------------------------------------------------------------------------------------------------------
# Noms des sorties d'outils (chacune devient un rang de −0,5 à +0,5 à chaque date)

PRIX_COLS = ["mom_1", "mom_3", "mom_6_1", "mom_12_1", "vol_1m", "vol_12m", "beta_12m", "idio_12m", "max_1m",
             "skew_12m", "haut_52s", "liquidite"]                                      # T-02
FOND_COLS = ["taille", "bm", "ep", "sp", "cfp", "ebitda_ev", "ebit_ev", "fcf_ev", "fcf_ev_avant_sbc",   # T-13 / T-07
             "dette_nette_ebitda", "dette_nette_actifs", "couverture_interets", "levier",          # T-08
             "gp_actifs", "marge_op", "roe", "cfo_actifs", "conversion_fcf",                    # T-01 / T-13
             "accruals", "non_monetaire", "croissance_ca", "croissance_actifs", "emission_actions",
             "capex_actifs",
             "acceleration_ca", "effet_ciseaux",                                                 # T-14
             "marge_brute", "stabilite_marge", "sga_ca", "rd_ca", "revenus_differes_ca",          # T-09
             # ajouts du 13/11/2026 : dette et liquidité (T-08), engagements, qualité, rachats, marque, énergie, banques
             "dette_a_refinancer_24m", "credit_disponible_actifs", "engagements_achat_ca", "loyers_ca",
             "depreciations_actifs", "restructuration_ca", "carnet_ca", "goodwill_actifs", "rachats_capitalisation",
             "rendement_dividende", "publicite_ca", "carburant_couts", "stocks_actifs", "depots_actifs",
             "pertes_latentes_fonds_propres",
             "part_non_annulable"]                                                               # DEC-92
SECTEUR_NEUTRE = ["bm", "ep", "sp", "cfp", "ebitda_ev", "ebit_ev", "fcf_ev"]
# drapeaux de présence par FAMILLE (audit du 14/11/2026 : « a_comptes » seul valait presque toujours 1 ;
# « historique_court » était constant, le S&P n'admettant pas de sociétés de moins de 6 mois)
DRAPEAUX = ["a_comptes", "a_historique_12m", "a_marge_brute", "a_ebitda", "a_dette", "ebitda_negatif"]
CTX_COLS = ["sp_1m", "sp_3m", "sp_12m", "vol_sp_1m", "vix", "vix_var_1m", "taux_court", "taux_long", "pente",
            "pente_var_12m", "eurusd_12m", "dispersion_1m"]


def _pivot(df, col):
    return df.pivot_table(index="date", columns="ticker", values=col, aggfunc="last").sort_index()


def _sic(dossier_sec, ciks):
    import orjson
    out = {}
    with zipfile.ZipFile(os.path.join(dossier_sec, "submissions.zip")) as z:
        for cik in ciks:
            try:
                d = orjson.loads(z.read("CIK%010d.json" % cik))
            except KeyError:
                continue
            out[cik] = str(d.get("sic") or "")
    return out


def _rang(x, avail):
    """Rang en coupe, de −0,5 à +0,5 parmi les titres disponibles ; manquant → 0."""
    out = np.zeros_like(x, dtype=np.float32)
    ok = avail & np.isfinite(x)
    n = ok.sum()
    if n >= 2:
        r = pd.Series(x[ok]).rank(method="average").values
        out[ok] = (r - 1) / (n - 1) - 0.5
    return out


def _rang_secteur(x, avail, secteur):
    out = _rang(x, avail)
    for s in np.unique(secteur[avail]):
        m = avail & (secteur == s)
        if (m & np.isfinite(x)).sum() >= 10:      # moins de 10 : rang global (audit B3)
            out[m] = _rang(np.where(m, x, np.nan), m)[m]
    return out


def _norm_ville(v):
    """« NEW  YORK », « ST. PAUL », « SAINT PAUL », « FT. LAUDERDALE » → une seule orthographe."""
    v = re.sub(r"[^A-Z ]", " ", str(v).upper())
    v = re.sub(r"\bSAINT\b", "ST", v)
    v = re.sub(r"\bFORT\b", "FT", v)
    v = re.sub(r"\bMOUNT\b", "MT", v)
    v = re.sub(r"\bHTS\b", "HEIGHTS", v)
    v = " ".join(v.split())
    return FAUTES_VILLES.get(v, v)


# fautes de saisie des en-têtes SEC (audit du 29/11/2026 : villes presque identiques dans le même État ; une faute
# scindait le groupe « même ville »). Los Altos / Los Gatos sont deux villes : non corrigé.
FAUTES_VILLES = {"CININNATI": "CINCINNATI", "SAND DIEGO": "SAN DIEGO", "DETRIOT": "DETROIT",
                 "EDIN PRARIE": "EDEN PRAIRIE", "PASEDENA": "PASADENA", "CH SCHAFFHAUSEN": "SCHAFFHAUSEN",
                 "GLENN ALLEN": "GLEN ALLEN", "GRAND CAYMAN KY": "GRAND CAYMAN"}


def _permnos_fnspid():
    """{« F:<symbole> »: PERMNO} des séries FNSPID validées."""
    f = chemin("donnees", "derive", "fnspid_valides.csv")
    if not os.path.exists(f):
        return {}
    d = pd.read_csv(f)
    d = d[d["statut"] == "valide"].dropna(subset=["permno"])
    return {"F:" + s_: int(p_) for s_, p_ in zip(d["symbole"], d["permno"])}


def _fnspid_13f():
    """{« F:<symbole> »} des séries FNSPID validées par le cours 13F de leur CUSIP (nom de l'émetteur vérifié), sans
    PERMNO : cours ramenés au niveau nominal (scripts/fnspid_valides.py), capitalisation par les actions SEC."""
    f = chemin("donnees", "derive", "fnspid_valides.csv")
    if not os.path.exists(f):
        return set()
    d = pd.read_csv(f)
    if "reference" not in d:
        return set()
    return {"F:" + s_ for s_ in d.loc[(d["statut"] == "valide") & (d["reference"] == "13f"), "symbole"]}


# colonnes de voisins (plan du 09/12/2026, architecte + littérature : Cohen-Frazzini 2008, Ali-Hirshleifer 2020, Lee et
# al. 2019) : rendement passé MOYEN des entreprises liées, pondéré par la force du lien (rang), par type de relation.
# Ordre des relations du tableau voisins [M,N,R,K] (panneau_meta « relations »).
RELATIONS_ORDRE = ["correlation", "tnic", "brevets", "clients", "fournisseurs", "contrats", "amont_vtnic", "aval_vtnic",
                   "dirigeants_communs", "evenements", "co_mentions", "actionnaires_communs"]
VOISINS_R1 = ["clients", "fournisseurs", "tnic", "brevets", "co_mentions", "actionnaires_communs", "correlation"]
VOISINS_R12 = ["clients", "fournisseurs", "tnic"]
COLS_VOISINS = (["voisins_r1_" + r for r in VOISINS_R1] + ["voisins_r12_" + r for r in VOISINS_R12])


def rendements_voisins(voisins, poids_v, mom1, mom12):
    """{colonne: [M,N]} : Σ_j w_ij·r_j / Σ_j w_ij sur les voisins j de i au mois a (liens datés ≤ a), r = rendement
    connu À la décision a (mom_1 : 21 séances jusqu'au jour de décision ; mom_12_1). NaN sans voisin coté."""
    M, N = mom1.shape
    out = {}
    ia = np.arange(M)[:, None, None]
    for noms, r_src, pref in ((VOISINS_R1, mom1, "voisins_r1_"), (VOISINS_R12, mom12, "voisins_r12_")):
        for nom in noms:
            r_ = RELATIONS_ORDRE.index(nom)
            if r_ >= voisins.shape[2]:
                continue
            v = voisins[:, :, r_, :]
            w = poids_v[:, :, r_, :].astype(np.float64)
            rg = r_src[ia, np.clip(v, 0, None)]
            ok = (v >= 0) & np.isfinite(rg) & (w > 0)
            sw = np.where(ok, w, 0.0).sum(-1)
            with np.errstate(all="ignore"):
                out[pref + nom] = np.where(sw > 0, np.where(ok, w * rg, 0.0).sum(-1) / sw, np.nan)
    return out


COLS_RETOUR_SAISON = ["retournement_secteur_1m", "saisonnalite_meme_mois"]


def retour_saison(mom1, R_m, secteur, dispo, ans=10, mini=3):
    """Variante 7 de la recherche du 09/12/2026 :
    - retournement_secteur_1m : rendement du dernier mois (connu à la décision) moins la moyenne de son secteur parmi
      les membres disponibles (Da-Liu-Schaumburg 2014 : seule la part résiduelle du retournement est significative) ;
    - saisonnalite_meme_mois : moyenne des rendements du MÊME mois calendaire que le mois à venir (a + 1) sur les
      `ans` années passées, mois a + 1 − 12k (k ≥ 1, donc ≤ a − 11 : connus) ; NaN sous `mini` années
      (Heston-Sadka 2008)."""
    M, N = mom1.shape
    retour = np.full((M, N), np.nan)
    for a in range(M):
        d = dispo[a] & np.isfinite(mom1[a])
        sec = secteur[a]
        for g in np.unique(sec[d]):
            m_ = d & (sec == g)
            retour[a, m_] = mom1[a, m_] - mom1[a, m_].mean()
    saison = np.full((M, N), np.nan)
    for a in range(M):
        j = [a + 1 - 12 * k for k in range(1, ans + 1) if a + 1 - 12 * k >= 0]
        if len(j) < mini:
            continue
        v = R_m[j]
        n = np.isfinite(v).sum(0)
        with np.errstate(all="ignore"):
            saison[a] = np.where(n >= mini, np.nanmean(v, 0), np.nan)
    return {"retournement_secteur_1m": retour, "saisonnalite_meme_mois": saison}


def construire(cfg, verbose=True):
    P = cfg["donnees"]
    dossier_sec = os.path.join(chemin(), P["sec"])
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    from ig.donnees.univers import membres_fin_de_mois
    from ig.donnees import tiingo
    dossier_prix = chemin(P.get("prix", "donnees/brut/prix"))
    act = prix.charger_actions(dossier_prix)
    mar = prix.charger_marche(dossier_prix)
    # anciens membres absents de Yahoo : séries Tiingo validées (clé « T:<symbole> »)
    prix_t, sym2tiingo, controle_t = tiingo.charger_valides(u)
    act = pd.concat([act, prix_t], ignore_index=True)
    # radiés restants : séries FNSPID validées par les prix CRSP (scripts/fnspid_valides.py, clé « F:<symbole> ») ;
    # clôtures ajustées des splits, sans dates de split → capitalisation par la formule CRSP (pas par la SEC)
    perm_fnspid = _permnos_fnspid()
    fnspid_13f = _fnspid_13f()     # 29/11/2026 : validées par CUSIP 13F (Frontier, WestRock) ; « f13 » plus bas = positions 13F
    fp_ = chemin("donnees", "derive", "prix_fnspid.parquet")
    if (perm_fnspid or fnspid_13f) and os.path.exists(fp_):
        prix_f = pd.read_parquet(fp_)
        prix_f = prix_f[prix_f["ticker"].isin(set(perm_fnspid) | fnspid_13f)]
        act = pd.concat([act, prix_f], ignore_index=True)
        for k_ in list(perm_fnspid) + sorted(fnspid_13f):
            sym2tiingo.setdefault(k_[2:], k_)
    # 29/11/2026 : radiés sans cours retrouvés dans trois jeux Kaggle, identité établie par CIK ou par le cours 13F du
    # CUSIP (nom de l'émetteur vérifié) ; cours nominaux → capitalisation par les actions SEC (scripts/cours_kaggle.py)
    fk_ = chemin("donnees", "derive", "prix_kaggle.parquet")
    if os.path.exists(fk_):
        prix_k = pd.read_parquet(fk_)
        prix_k = prix_k[~prix_k["ticker"].str[2:].isin(set(sym2tiingo))]      # jamais à la place d'une série existante
        act = pd.concat([act, prix_k], ignore_index=True)
        for k_ in sorted(prix_k["ticker"].unique()):
            sym2tiingo.setdefault(k_[2:], k_)
    C, O, CS, V, SPL = (_pivot(act, k) for k in ("c", "o", "cs", "v", "split"))
    M_ = {k: mar[mar["ticker"] == k].set_index("date").sort_index() for k in mar["ticker"].unique()}
    jours = M_["sp_tr"].index
    jours = jours[jours >= pd.Timestamp(P["prix_debut_telechargement"])]
    # mêmes colonnes partout : un titre sans AUCUNE ouverture (cours CRSP du jeu Johnbrick, E25) disparaissait du
    # tableau croisé O et décalait les indices (IndexError du 09/12/2026)
    C, O, CS, V, SPL = (x.reindex(index=jours, columns=C.columns) for x in (C, O, CS, V, SPL))
    tick = list(C.columns)
    ti = {t: i for i, t in enumerate(tick)}
    Cv, Ov, CSv, Vv = (x.values.astype(np.float64) for x in (C, O, CS, V))
    SPLv = np.nan_to_num(SPL.values.astype(np.float64), nan=1.0)
    SPLv[SPLv <= 0] = 1.0
    # vrais splits (nombre d'actions) : Yahoo enregistre certaines scissions comme des splits (EBAY/PayPal 2,376…) ;
    # le cours ajusté reste juste, mais aucune action n'a été créée. Décisions vérifiées : splits_corriges.csv
    SPLv_vrai = SPLv.copy()
    sc_p = chemin("donnees", "brut", "sp500", "splits_corriges.csv")
    n_splits_corriges = 0
    if os.path.exists(sc_p):
        jidx = {d: k for k, d in enumerate(jours)}
        for r in pd.read_csv(sc_p).dropna(subset=["split_vrai"]).itertuples():
            i_, k_ = ti.get(r.ticker), jidx.get(pd.Timestamp(r.date))
            if i_ is not None and k_ is not None and abs(SPLv[k_, i_] - r.split_yahoo) < 1e-3 * max(1.0, r.split_yahoo):
                if abs(SPLv_vrai[k_, i_] - r.split_vrai) > 1e-9:
                    n_splits_corriges += 1
                SPLv_vrai[k_, i_] = r.split_vrai
    D, N = Cv.shape

    # ---- calendrier mensuel
    mois_tous = pd.period_range(pd.Period(P["debut"], "M"), pd.Period(jours[-1], "M"), freq="M")
    jp = pd.PeriodIndex(jours, freq="M")
    d_idx, e_idx, mois = [], [], []
    for m in mois_tous:
        ii = np.where(jp == m)[0]
        if not len(ii) or ii[-1] + 1 >= D:
            continue
        mois.append(m)
        d_idx.append(ii[-1])
        e_idx.append(ii[-1] + 1)
    d_idx, e_idx = np.array(d_idx), np.array(e_idx)
    M = len(mois)

    # ---- symboles membres → séries Yahoo, contrôle de couverture (un symbole repris par une autre société est écarté)
    premier_cours = {t: jours[np.argmax(np.isfinite(Cv[:, ti[t]]))] for t in tick if np.isfinite(Cv[:, ti[t]]).any()}
    # corrections manuelles : symbole repris par une autre société (ex. IR : Ingersoll-Rand plc → TT en 2020,
    # puis Gardner Denver sous IR) ; avant `valide_depuis`, le symbole est traité comme sans cours
    corr_p = chemin("donnees", "brut", "sp500", "corrections.csv")
    corrections = pd.read_csv(corr_p, comment="#") if os.path.exists(corr_p) else pd.DataFrame(
        columns=["symbole", "valide_depuis"])
    valide_depuis = {r.symbole: pd.Timestamp(r.valide_depuis) for r in corrections.itertuples()}
    rp_ = chemin("donnees", "brut", "sp500", "renommages.csv")
    ren_tab = pd.read_csv(rp_, comment="#") if os.path.exists(rp_) else pd.DataFrame(columns=["ancien", "nouveau"])
    ren_verifies = set(ren_tab["ancien"])
    ren_cible = {a_: n_.replace(".", "-") for a_, n_ in zip(ren_tab["ancien"], ren_tab["nouveau"]) if isinstance(n_, str)}
    u = u.copy()
    u["yahoo_ok"] = False
    u["valide_depuis"] = pd.NaT
    for k, r in u.iterrows():
        if r["mode"] == "sans_cours":
            # aucun cours Yahoo lors de la résolution : un fragment apparu depuis (EA, AVB, CMA, QRVO, WBD : une seule
            # ligne après leur radiation) ne doit pas masquer la série Tiingo / FNSPID validée
            continue
        y = r["yahoo"] if isinstance(r["yahoo"], str) else r["symbole"].replace(".", "-")
        if y not in premier_cours:
            continue
        u.at[k, "yahoo"] = y
        debut_attendu = max(r["premier"], jours[0])
        couvre = premier_cours[y] <= debut_attendu + pd.Timedelta(days=31)
        if r["mode"] == "renomme":
            # un renommage doit avoir un historique continu ; sinon la série Yahoo est celle d'une autre société.
            # Renommage VÉRIFIÉ (renommages.csv, même CIK) : historique partiel accepté depuis son début (ARNC → HWM)
            u.at[k, "yahoo_ok"] = couvre or r["symbole"] in ren_verifies
            if not couvre and r["symbole"] in ren_verifies:
                u.at[k, "valide_depuis"] = premier_cours[y] + pd.Timedelta(days=31)
        else:
            # symbole actuel : seulement à partir du début de son historique Yahoo (+ 1 mois)
            u.at[k, "yahoo_ok"] = True
            u.at[k, "valide_depuis"] = max(premier_cours[y] + pd.Timedelta(days=31),
                                           valide_depuis.get(r["symbole"], pd.Timestamp("1900-01-01")))
    rejet_couverture = u[(u["yahoo"].isin(list(premier_cours))) & ~u["yahoo_ok"]]["symbole"].tolist()
    partiels = {r.symbole: str(r.valide_depuis.date()) for r in u.itertuples()
                if r.yahoo_ok and pd.notna(r.valide_depuis) and r.valide_depuis > max(r.premier, jours[0]) +
                pd.Timedelta(days=31)}
    sym2y = {r.symbole: r.yahoo for r in u.itertuples() if r.yahoo_ok}
    sym_debut = {r.symbole: r.valide_depuis for r in u.itertuples() if r.yahoo_ok and pd.notna(r.valide_depuis)}
    sym2cik = {r.symbole: (int(r.cik) if pd.notna(r.cik) else None) for r in u.itertuples()}
    # radiés : série Tiingo et CIK retrouvé par le nom (scripts/recuperer_sorties.py)
    sorties_p = chemin("donnees", "derive", "sorties_index.csv")
    if os.path.exists(sorties_p):
        for r in pd.read_csv(sorties_p).dropna(subset=["cik"]).itertuples():
            if sym2cik.get(r.symbole) is None:
                sym2cik[r.symbole] = int(r.cik)
    # CIK vérifiés à la main (donnees/brut/sp500/cik_manuels.csv) pour les symboles absents de l'univers (entités
    # créées pour un symbole repris par une autre société : TFCFA-201903 = 21st Century Fox)
    cm_p = chemin("donnees", "brut", "sp500", "cik_manuels.csv")
    if os.path.exists(cm_p):
        for r in pd.read_csv(cm_p, comment="#").itertuples():
            if sym2cik.get(r.symbole) is None:
                sym2cik[r.symbole] = int(r.cik)
    for x, cle in sym2tiingo.items():
        sym2y.setdefault(x, cle)
    # renommage vérifié vers une société sans série Yahoo : série Tiingo / FNSPID validée du successeur, si elle
    # couvre la période de l'ancien symbole (Tiingo suit la société sous ses symboles successifs : COG → CTRA,
    # DISCA → WBD)
    prem_u = dict(zip(u["symbole"], u["premier"]))
    for x, nv in ren_cible.items():
        k_ = sym2tiingo.get(nv)
        if k_ is None or k_ not in premier_cours or x not in prem_u:
            continue
        actuel_ok = x in sym2y and x not in sym_debut
        if actuel_ok:
            continue
        sym2y[x] = k_
        debut_attendu = max(prem_u[x], jours[0])
        if premier_cours[k_] > debut_attendu + pd.Timedelta(days=31):
            sym_debut[x] = premier_cours[k_] + pd.Timedelta(days=31)
        else:
            sym_debut.pop(x, None)
    membres = membres_fin_de_mois(mois[0], mois[-1])
    # même titre listé sous deux noms dans la composition (« AET » et « AET-201811 », même CIK, même fichier de
    # cours) : un seul nœud, sinon la société compte deux fois et sa capitalisation est partagée entre les deux
    alias = {}
    for x in list(sym2y):
        mm = re.match(r"^(.+)-(\d{6})$", x)
        if mm and mm.group(1) in sym2y and sym2cik.get(x) and sym2cik.get(x) == sym2cik.get(mm.group(1)):
            alias[x] = mm.group(1)
    membres = {m: {alias.get(x, x) for x in s_} for m, s_ in membres.items()}
    # symbole repris par une autre société : avant la date, le membre est l'ancien porteur (symboles_dates.csv)
    sd_p = chemin("donnees", "brut", "sp500", "symboles_dates.csv")
    if os.path.exists(sd_p):
        for r_ in pd.read_csv(sd_p, comment="#").itertuples():
            lim = pd.Period(pd.Timestamp(r_.avant), "M")
            for m in membres:
                if m < lim and r_.symbole in membres[m]:
                    membres[m] = (membres[m] - {r_.symbole}) | {r_.devient}
    if verbose and alias:
        print("   symboles fusionnés (même titre) : %s" % alias, flush=True)

    membre = np.zeros((M, N), bool)
    sans_cours = np.zeros(M, int)
    n_membres = np.zeros(M, int)
    cik_de = {}
    absences = []          # contrôle K15 : (mois, symbole, clé, cause) de chaque membre absent du panneau
    sym_de = {}
    for a, m in enumerate(mois):
        s = membres.get(m, set())
        n_membres[a] = len(s)
        for x in s:
            y = sym2y.get(x)
            if y is not None and x in sym_debut and jours[d_idx[a]] < sym_debut[x]:
                absences.append((str(m), x, y, "cours_pas_encore_valide"))
                y = None
            elif y is None or y not in ti:
                absences.append((str(m), x, y, "aucune_serie_de_cours"))
            if y is None or y not in ti:
                sans_cours[a] += 1
                continue
            i = ti[y]
            if np.isfinite(Cv[d_idx[a], i]) and np.isfinite(Ov[e_idx[a], i]):
                membre[a, i] = True
                cik_de[y] = sym2cik.get(x)
                sym_de[(a, i)] = x
            else:
                sans_cours[a] += 1
                absences.append((str(m), x, y, "cours_manquant_a_la_decision"))

    # ---- comptes SEC connus à chaque date de décision
    faits = pd.read_parquet(chemin("donnees", "derive", "sec_faits.parquet"))
    dates_dec = jours[d_idx]
    ciks = sorted({c for c in cik_de.values() if c})
    par_cik = dict(tuple(faits.groupby("cik")))
    CLES = ["rev", "gp", "cor", "oi", "ni", "cfo", "da", "capex", "sbc", "int", "sga", "rd", "assets", "liab", "lse",
            "eq", "cash", "dlt", "dct", "stb", "defrev", "float",
            # ajouts du 13/11/2026 (sec.py) : dette, liquidité, engagements, carnet, qualité, banques, énergie
            "imp", "restr", "buyb", "div", "fuel", "adv", "dette_12m", "dette_an2", "credit_dispo", "engag_achat", "engag_non_annul", "loyers_futurs",
            "loyers", "carnet", "goodwill", "stocks", "depots", "afs_pertes", "htm", "htm_jv",
            # ajouts du 14/11/2026 (ROIC, BFR)
            "tax", "pretax", "creances", "fourn"]
    F = {k: np.full((M, len(ciks)), np.nan) for k in CLES}
    F_an = {k: np.full((M, len(ciks)), np.nan) for k in ("rev", "assets")}
    SH = np.full((M, len(ciks)), np.nan)
    SH_FIN = np.full((M, len(ciks)), np.datetime64("NaT"), dtype="datetime64[ns]")
    NSH_AN = np.full((M, len(ciks)), np.nan)
    NSH = np.full((M, len(ciks)), np.nan)
    ACC = np.full((M, len(ciks)), np.nan)
    CIS = np.full((M, len(ciks)), np.nan)
    MB_STAB = np.full((M, len(ciks)), np.nan)
    SHK = [np.full((M, len(ciks)), np.nan) for _ in range(3)]
    SHK_FIN = [np.full((M, len(ciks)), np.datetime64("NaT"), dtype="datetime64[ns]") for _ in range(3)]
    SHK_DEP = [np.full((M, len(ciks)), np.datetime64("NaT"), dtype="datetime64[ns]") for _ in range(3)]
    FL = np.full((M, len(ciks)), np.nan)
    FL_FIN = np.full((M, len(ciks)), np.datetime64("NaT"), dtype="datetime64[ns]")
    FL_SH = np.full((M, len(ciks)), np.nan)                       # actions à la date du flottant
    FL_SH_DEP = np.full((M, len(ciks)), np.datetime64("NaT"), dtype="datetime64[ns]")
    dd_dec = dates_dec.values.astype("datetime64[ns]")
    for j, cik in enumerate(ciks):
        g = par_cik.get(cik)
        if g is None:
            continue
        g = sec.ParCle(g)                  # faits groupés une fois par clé (profil du 09/12/2026)
        fins_k = {}
        for k in CLES:
            s = sec.series_cle(g, k)
            F[k][:, j], fins_k[k] = sec.connue_a(s, dates_dec)
            if k in F_an:
                F_an[k][:, j], _ = sec.connue_a(s, dates_dec, decalage_an=True)
        # poste de BILAN périmé : une société qui cesse de publier un poste gardait sa dernière valeur sans limite
        # (HII 2020 : dette courante de 2011-09 ajoutée à la dette longue de 2020, dette ×5 ; section C lot 3,
        # 08/12/2026). Écart à la fin du dernier bilan (actifs) : ≤ 300 jours pour la dette courante et les emprunts
        # courts (certaines sociétés ne les publient qu'au 10-K : 121-280 jours gardés ; au-delà de 400 jours, 2 693
        # et 5 767 valeurs abandonnées sur 300 sociétés), ≤ 550 jours pour les autres postes (18 mois, décalage d'exercice)
        f_ref = fins_k["assets"]
        for k in CLES:
            # postes de bilan us-gaap seulement : le flottant (dei, page de garde, mesuré à la fin du T2 fiscal et publié
            # une fois par an) a 450 jours d'écart au bilan d'août à novembre (Apple) et ne doit pas être effacé
            if k == "assets" or k not in sec.INSTANTS:
                continue
            # autres postes : 550 j (18 mois : décalage d'exercice, poste publié seulement au 10-K) ; au-delà, poste
            # abandonné (pertes latentes après ASU 2016-01, crédit disponible : ~75 % des valeurs effacées ont > 800 j)
            lim = np.timedelta64(300 if k in ("dct", "stb") else 550, "D")
            ecart = f_ref - fins_k[k]
            perime = ~np.isnat(f_ref) & ~np.isnat(fins_k[k]) & (ecart > lim)
            F[k][perime, j] = np.nan
        # portefeuille HTM et sa juste valeur : du MÊME bilan, sinon la perte latente mêle deux dates (PNC 2018-12 : juste
        # valeur de 2013 soustraite du coût de 2018 → 0,195 au lieu de −0,027 ; section C lot 5, 09/12/2026)
        f1, f2 = fins_k["htm"], fins_k["htm_jv"]
        decal = ~np.isnat(f1) & ~np.isnat(f2) & (np.abs(f1 - f2) > np.timedelta64(45, "D"))
        F["htm"][decal, j] = np.nan
        F["htm_jv"][decal, j] = np.nan
        # nombre d'actions : la mesure la plus récente parmi page de garde, bilan, moyenne pondérée
        cands = []
        sh_series = {}
        for q, k in enumerate(("sh_dei", "sh", "nsh")):
            s = sec.series_cle(g, k)
            sh_series[k] = s
            v, f, dep = sec.connue_a(s, dates_dec, avec_depot=True)
            cands.append((v, f))
            SHK[q][:, j], SHK_FIN[q][:, j], SHK_DEP[q][:, j] = v, f, dep
            if k == "nsh":
                NSH[:, j] = v
                NSH_AN[:, j], _ = sec.connue_a(s, dates_dec, decalage_an=True)
        FL[:, j], FL_FIN[:, j] = sec.connue_a(sec.series_cle(g, "float"), dates_dec)
        # nombre d'actions À LA DATE DU FLOTTANT (fin du T2 fiscal) : le flottant publié (en $) se divise par la
        # capitalisation de cette même date, jamais par celle du dernier dépôt — après une fusion ou une émission les
        # actions doublent et le flottant tombait à ≈ 0,5 pendant 15 mois (FIS, GPN, RTX, TFC, IR 2019-2020 ; contrôle
        # Vanguard N-PORT du 11/12/2026). Bilan (même instant, ± 45 j), sinon moyenne pondérée du trimestre (± 45 j),
        # sinon page de garde ANTÉRIEURE (≤ 120 j avant : une page de garde postérieure peut suivre la fusion)
        ff_j = FL_FIN[:, j]
        if not np.isnat(ff_j).all():
            for k_, avant, apres_ in (("sh", 45, 45), ("nsh", 45, 45), ("sh_dei", 120, 0)):
                s_ = sh_series[k_]
                if s_ is None or not len(s_):
                    continue
                fins_ = s_["fin"].values.astype("datetime64[ns]")
                disp_ = s_["disponible"].values.astype("datetime64[ns]")
                val_ = s_["valeur"].values.astype(float)
                ec_de = {}                         # écarts calculés une fois par date de flottant (≈ 1 par an)
                for a in np.where(~np.isnat(ff_j) & np.isnan(FL_SH[:, j]))[0]:
                    if ff_j[a] not in ec_de:
                        ec_ = (fins_ - ff_j[a]).astype("timedelta64[D]").astype(np.int64)
                        ec_de[ff_j[a]] = (ec_, (ec_ >= -avant) & (ec_ <= apres_) & (val_ > 5e6))
                    ec, fen = ec_de[ff_j[a]]
                    ok = fen & (disp_ < dd_dec[a])
                    if ok.any():
                        r = np.where(ok)[0]
                        r = r[np.argmin(np.abs(ec[r]))]
                        FL_SH[a, j] = val_[r]
                        FL_SH_DEP[a, j] = max(disp_[r], fins_[r])
        for a in range(M):
            best = None
            for v, f in cands:
                # moins de 5 millions d'actions : valeur aberrante (unités, équivalent classe A) → ignorée
                if np.isfinite(v[a]) and v[a] > 5e6 and (best is None or f[a] > best[1]):
                    best = (v[a], f[a])
            if best:
                SH[a, j], SH_FIN[a, j] = best
        # T-14 : accélération du CA et effet ciseaux sur trimestres
        gq, gp_ = sec.trimestre_yoy(g, "rev", dates_dec)
        ACC[:, j] = gq - gp_
        rq = sec._sel(g, "rev")[["fin", "valeur", "disponible"]].set_index("fin")
        oq = sec._sel(g, "oi")[["fin", "valeur", "disponible"]].set_index("fin")
        if len(rq) and len(oq):
            jj = rq.join(oq, lsuffix="_r", rsuffix="_o", how="inner")
            cout = pd.DataFrame({"cik": cik, "cle": "cout", "fin": jj.index.values,
                                 "valeur": (jj["valeur_r"] - jj["valeur_o"]).values,
                                 "disponible": np.maximum(jj["disponible_r"].values, jj["disponible_o"].values)})
            cq, _ = sec.trimestre_yoy(cout, "cout", dates_dec)
            CIS[:, j] = cq - gq
        # T-09 : stabilité de la marge brute (écart-type sur 12 trimestres publiés)
        gpq = sec._sel(g, "gp")[["fin", "valeur", "disponible"]].set_index("fin")
        if len(gpq) and len(rq):
            jj = gpq.join(rq, lsuffix="_g", rsuffix="_r", how="inner")
            jj = jj[jj["valeur_r"] > 0]
            mb = (jj["valeur_g"] / jj["valeur_r"]).values
            disp = np.maximum(jj["disponible_g"].values, jj["disponible_r"].values)
            for a, d in enumerate(dates_dec.values):
                ok = np.where(disp < d)[0]
                if len(ok) >= 6:
                    MB_STAB[a, j] = -np.std(mb[ok[-12:]])
        if verbose and j % 100 == 0:
            print("  comptes : %d / %d" % (j, len(ciks)), flush=True)
    cj = {c: j for j, c in enumerate(ciks)}

    # ---- capitalisation : cours brut(d) × actions(e) × VRAIS splits entre e et d.
    # Cours brut(d) = cs(d) × splits Yahoo postérieurs à d (cs est ajusté par Yahoo, scissions comprises) ; le nombre
    # d'actions publié à e ne change qu'avec les vrais splits (SPLv_vrai), pas avec une scission.
    # Contrôle contre le flottant publié (dei:EntityPublicFloat, mesuré à e_f) : cap_flottant = F × brut(d) / brut(e_f)
    # × vrais splits entre e_f et d ; pris si le nombre d'actions manque ou est invraisemblable.
    cum_y = np.cumprod(SPLv[::-1], axis=0)[::-1]            # produit des splits Yahoo à partir du jour t inclus
    cum_v = np.cumprod(SPLv_vrai[::-1], axis=0)[::-1]       # idem, vrais splits

    def apres(cum, i, k):  # produit strictement après le jour d'indice k
        return cum[k + 1, i] if k + 1 < D else 1.0

    def k_de(date):  # dernier jour de bourse ≤ date
        return int(np.searchsorted(jours.values, np.datetime64(date), side="right") - 1)

    def brut(i, k):
        return CSv[k, i] * apres(cum_y, i, k)

    def vrais_entre(i, k0, k1):  # vrais splits strictement après k0 et jusqu'à k1 inclus
        return apres(cum_v, i, k0) / apres(cum_v, i, k1)

    # total des 13F par titre et trimestre (actions brutes à la date du portefeuille) : témoin indépendant
    t13 = {}
    pos_p13 = chemin("donnees", "derive", "positions_13f.parquet")
    if os.path.exists(pos_p13):
        _p = pd.read_parquet(pos_p13, columns=["ticker", "rdate", "actions"])
        for (tk_, rd_), v_ in _p.groupby(["ticker", "rdate"])["actions"].sum().items():
            t13.setdefault(tk_, []).append((pd.Timestamp(rd_), float(v_)))
        del _p

    dv = np.nan_to_num(CSv * Vv)
    dv63 = pd.DataFrame(dv).rolling(63, min_periods=20).mean().values

    # ---- actions PAR CLASSE d'après CRSP (base Backus-Conlon-Sinkinson, 1999 T1 → 2017 T3, DEC-74) : un trimestre est
    # visible 45 jours après sa fin (délai 13F) et au plus 200 jours ; retenu seulement si le prix CRSP concorde avec
    # notre cours brut à 5 % près (contrôle de la série et du PERMNO). Capitalisation de la classe cotée, sans les
    # classes non cotées (Hershey B, Meta B, Alphabet B…), comme la pondération S&P.
    cap_crsp = np.full((M, N), np.nan)
    cap_crsp_long = np.full((M, N), np.nan)   # dernier trimestre CRSP prolongé jusqu'à 3 ans (repli sans SEC : Tyson)
    crsp_rejets = 0
    pt_p = chemin("donnees", "derive", "permno_ticker.csv")
    bcs_p = chemin("donnees", "brut", "bcs_13f", "out_scrape.parquet")
    if os.path.exists(pt_p) and os.path.exists(bcs_p):
        _pt = pd.read_csv(pt_p)
        _pt = _pt[_pt["statut"].isin(["ok", "ok_volume", "ok_classe", "ok_prix"]) & _pt["permno"].notna()]
        perm_de = {ti[t_]: int(pm) for t_, pm in zip(_pt["ticker"], _pt["permno"]) if t_ in ti}
        perm_de.update({ti[k_]: pm for k_, pm in perm_fnspid.items() if k_ in ti})
        sans_splits = {ti[k_] for k_ in perm_fnspid if k_ in ti}
        _o = pd.read_parquet(bcs_p, columns=["rdate", "permno", "prc", "shares_outstanding"])
        _o = _o[_o["permno"].isin(set(perm_de.values())) & (_o["shares_outstanding"] > 0)]
        _o = _o.drop_duplicates(["rdate", "permno"])
        _o["rdate"] = pd.to_datetime(_o["rdate"].astype(str), format="%Y%m%d")
        par_perm = {pm: g.sort_values("rdate") for pm, g in _o.groupby("permno")}
        dd_np = dates_dec.values
        for i, pm in perm_de.items():
            g = par_perm.get(pm)
            if g is None:
                continue
            rd = g["rdate"].values
            sh = g["shares_outstanding"].values * 1e3
            pr = np.abs(g["prc"].values)
            ks = np.array([k_de(x) for x in rd])
            if i in sans_splits:      # déjà validé par paliers de splits (fnspid_valides.py)
                okq = np.array([k >= 0 and np.isfinite(CSv[k, i]) and CSv[k, i] > 0 for k in ks], bool)
            else:
                okq = np.array([k >= 0 and np.isfinite(brut(i, k)) and brut(i, k) > 0 and pr_ > 0
                                and abs(np.log(pr_ / brut(i, k))) < np.log(1.05) for k, pr_ in zip(ks, pr)], bool)
            crsp_rejets += int((~okq).sum())
            rd, sh, ks = rd[okq], sh[okq], ks[okq]
            if not len(rd):
                continue
            vis = rd + np.timedelta64(45, "D")
            for a in range(M):
                if not membre[a, i]:
                    continue
                q = int(np.searchsorted(vis, dd_np[a], side="right") - 1)
                if q < 0 or (dd_np[a] - rd[q]) > np.timedelta64(1100, "D"):
                    continue
                kd = d_idx[a]
                if i in sans_splits:  # capitalisation CRSP × évolution du cours ajusté des splits
                    c = sh[q] * pr[okq][q] * CSv[kd, i] / CSv[ks[q], i]
                else:
                    c = brut(i, kd) * sh[q] * vrais_entre(i, ks[q], kd)
                if np.isfinite(c) and c > 0:
                    if (dd_np[a] - rd[q]) <= np.timedelta64(200, "D"):
                        cap_crsp[a, i] = c
                    else:
                        cap_crsp_long[a, i] = c
    cap_classe = np.full((M, N), np.nan)
    cap_firme = np.full((M, N), np.nan)
    cap_fl = np.full((M, N), np.nan)       # flottant publié (dei:EntityPublicFloat) ramené au cours du jour
    f_meme = np.full((M, N), np.nan)       # coefficient de flottant mesuré à la date du flottant (actions d'alors)
    source_cap = {"actions": 0, "flottant": 0, "aucune": 0, "splits_corriges": n_splits_corriges}
    echelle = {}
    actions_aj = np.full((M, N), np.nan)   # nombre d'actions implicite de l'entreprise, unités d'aujourd'hui
    for y, cik in cik_de.items():
        i = ti[y]
        # F: validées par CRSP : sans dates de split → capitalisation CRSP, pas de cours brut ; F: validées par 13F et
        # K: (Kaggle) : cours nominaux → capitalisation par les actions SEC comme les autres
        if cik is None or cik not in cj or (y.startswith("F:") and y not in fnspid_13f):
            continue
        j = cj[cik]
        n_fl = 0
        sources_aj = np.full((M, 3), np.nan)     # nombre d'actions de chaque source, en unités d'aujourd'hui
        for a in range(M):
            if not membre[a, i]:
                continue
            kd = d_idx[a]
            pb = brut(i, kd)
            dvj = dv63[kd, i]

            def plausible(c):  # capitalisation / volume quotidien en dollars entre 1 et 5 000 jours (20 rejetait AMD, AAL, CCL : titres très échangés) ; < 20 000 Md$
                if not np.isfinite(c) or not (1e8 <= c <= 2e13):
                    return False
                return not (np.isfinite(dvj) and dvj > 0) or 1 <= c / dvj <= 5000
            # une capitalisation par source d'actions (page de garde, bilan, moyenne pondérée) ; médiane des
            # sources vraisemblables, robuste à une source fausse
            caps = []
            for q in range(3):
                v = SHK[q][a, j]
                if np.isfinite(v) and v > 5e6 and not pd.isna(SHK_FIN[q][a, j]):
                    # splits appliqués à partir de la date de DÉPÔT : un dépôt postérieur à un split présente le
                    # nombre d'actions déjà ajusté, même pour une fin de période antérieure (BEN 2013 : ×3 compté 2 fois)
                    base = SHK_DEP[q][a, j] if not pd.isna(SHK_DEP[q][a, j]) else SHK_FIN[q][a, j]
                    kf = k_de(max(base, SHK_FIN[q][a, j]))
                    if kf < 0:
                        continue
                    c = pb * v * vrais_entre(i, kf, kd)
                    if plausible(c):
                        caps.append(c)
                        sources_aj[a, q] = v * apres(cum_v, i, kf)
            c_fl = np.nan
            if np.isfinite(FL[a, j]) and FL[a, j] > 0 and not pd.isna(FL_FIN[a, j]):
                k = k_de(FL_FIN[a, j])
                if k >= 0 and np.isfinite(CSv[k, i]) and CSv[k, i] > 0:
                    c_fl = FL[a, j] * pb / brut(i, k) * vrais_entre(i, k, kd)
                    # coefficient à date unique : flottant / (cours brut × actions, au jour du flottant)
                    if np.isfinite(FL_SH[a, j]) and not pd.isna(FL_SH_DEP[a, j]):
                        kp = k_de(FL_SH_DEP[a, j])
                        if kp >= 0:
                            n_k = FL_SH[a, j] / vrais_entre(i, k, kp) if kp >= k else FL_SH[a, j] * vrais_entre(i, kp, k)
                            c_k = brut(i, k) * n_k
                            # borne de plausibilité (relecteur-code 11/12) : hors de [0,2 ; 1,3], actions d'une
                            # seule classe (Alphabet, Berkshire…) ou autre échelle → ancien rapport au jour
                            if np.isfinite(c_k) and c_k > 0 and 0.2 <= FL[a, j] / c_k <= 1.3:
                                f_meme[a, i] = FL[a, j] / c_k
            if np.isfinite(c_fl) and c_fl > 0:
                cap_fl[a, i] = c_fl
            if caps:
                cap_firme[a, i] = float(np.median(caps))
                source_cap["actions"] += 1
            elif plausible(c_fl):
                cap_firme[a, i] = c_fl
                source_cap["flottant"] += 1
                n_fl += 1
            else:
                source_cap["aucune"] += 1
        # nombre d'actions implicite en unités d'aujourd'hui (invariant aux vrais splits) comparé à sa médiane des
        # 24 mois PASSÉS. Un saut d'un facteur > 2 n'est corrigé que s'il n'est CONFIRMÉ ni par deux sources SEC
        # concordantes (à 15 %), ni, pour une hausse, par le total des 13F (fusion, émission : AIG 2011, KMI 2014…)
        brut_d = np.array([brut(i, k) for k in d_idx])
        aj_d = np.array([apres(cum_v, i, k) for k in d_idx])
        sa = cap_firme[:, i] / brut_d * aj_d
        sa_obs = sa.copy()       # la médiane se calcule sur les valeurs OBSERVÉES : une valeur corrigée ne doit pas
        #                          réalimenter la médiane, sinon un vrai saut est refusé en boucle (KMI 2015–2016)
        f13 = sorted(t13.get(y, []))                 # positions 13F indexées par la clé du panneau
        for a in range(M):
            passe = sa_obs[max(0, a - 24):a]
            passe = passe[np.isfinite(passe)]
            if not (np.isfinite(sa[a]) and len(passe) >= 6):
                continue
            med = np.median(passe)
            if abs(np.log(sa[a] / med)) <= np.log(2):
                continue
            src = sources_aj[a][np.isfinite(sources_aj[a])]
            confirme = (np.abs(np.log(src / sa[a])) < np.log(1.15)).sum() >= 2
            # témoin CRSP (actions de la classe, visibles 45 jours après le trimestre) : confirme le nouveau niveau
            if not confirme and np.isfinite(cap_crsp[a, i]) and cap_crsp[a, i] > 0:
                confirme = abs(np.log(cap_crsp[a, i] / cap_firme[a, i])) < np.log(1.15)
            if not confirme and sa[a] > med and f13:
                dd = dates_dec[a]
                prec = [(rd_, v_) for rd_, v_ in f13 if rd_ <= dd and (dd - rd_).days <= 100]
                if prec:
                    rd_, v_ = prec[-1]
                    confirme = v_ * apres(cum_v, i, k_de(rd_)) > 1.25 * med
            if confirme:
                source_cap["saut_confirme"] = source_cap.get("saut_confirme", 0) + 1
                continue
            cap_firme[a, i] = med / aj_d[a] * brut_d[a]
            source_cap["corrige_historique"] = source_cap.get("corrige_historique", 0) + 1
        actions_aj[:, i] = cap_firme[:, i] / brut_d * aj_d
        if n_fl:
            echelle[y] = n_fl
    # capitalisation de chaque CLASSE cotée (DEC-74) :
    #  1) CRSP visible : actions de la classe × cours ;
    #  2) sinon, si la classe a un historique CRSP : capitalisation SEC de l'entreprise × part de la classe mesurée
    #     sur les 6 derniers mois PASSÉS où les deux existent (après 2017 : Meta, Alphabet, Visa, Berkshire…) ;
    #  3) sinon une seule classe : capitalisation de l'entreprise ; plusieurs : prorata des volumes en dollars.
    # Capitalisation de l'entreprise : SEC (toutes classes) ; à défaut (avant 2009), somme des classes CRSP.
    par_firme = {}
    for i in range(N):
        if membre[:, i].any():
            y = tick[i]
            cik = cik_de.get(y)
            par_firme.setdefault(cik if cik is not None else ("seul", y), []).append(i)
    both = np.isfinite(cap_crsp) & np.isfinite(cap_firme) & (cap_firme > 0)
    rapport = np.where(both, cap_crsp / np.where(both, cap_firme, 1.0), np.nan)
    source_cap["classe_crsp"] = 0
    source_cap["classe_part_crsp"] = 0
    for a in range(M):
        for _cle_f, idx in par_firme.items():
            idx = [i for i in idx if membre[a, i]]
            if not idx:
                continue
            tot = np.nanmax([cap_firme[a, i] for i in idx]) if np.isfinite([cap_firme[a, i] for i in idx]).any() \
                else np.nan
            reste = []
            for i in idx:
                if np.isfinite(cap_crsp[a, i]):
                    cap_classe[a, i] = cap_crsp[a, i]
                    source_cap["classe_crsp"] += 1
                    continue
                h = rapport[:a, i]
                k_h = np.where(np.isfinite(h))[0]
                h = h[k_h][-6:]
                # part de classe reportée seulement si la STRUCTURE n'a pas changé depuis la dernière mesure CRSP :
                # nombre d'actions de l'entreprise à ±30 % (fusion, conversion de classes : WBD 2022-08 → 2023-05,
                # 4,7 Md$ au lieu de 23 ; section C, 08/12/2026)
                if len(k_h):
                    s0, s1 = actions_aj[k_h[-1], i], actions_aj[a, i]
                    if np.isfinite(s0) and np.isfinite(s1) and s0 > 0 and s1 > 0 and abs(np.log(s1 / s0)) > np.log(1.3):
                        h = h[:0]
                base_i = cap_firme[a, i] if np.isfinite(cap_firme[a, i]) else tot   # même cours que la classe
                if len(h) and np.isfinite(base_i):
                    r_ = float(np.median(h))
                    if abs(np.log(r_)) > np.log(1.03) or len(idx) > 1:
                        cap_classe[a, i] = base_i * min(max(r_, 0.02), 1.05)
                        source_cap["classe_part_crsp"] += 1
                        continue
                reste.append(i)
            if reste:
                if len(idx) == 1:
                    cap_classe[a, reste[0]] = tot
                else:
                    deja = np.nansum([cap_classe[a, i] for i in idx if i not in reste])
                    dispo_tot = tot - deja if np.isfinite(tot) else np.nan
                    vol = np.array([dv63[d_idx[a], i] for i in reste])
                    part = vol / vol.sum() if vol.sum() > 0 else np.full(len(reste), 1 / len(reste))
                    for i, p_ in zip(reste, part):
                        cap_classe[a, i] = dispo_tot * p_ if np.isfinite(dispo_tot) and dispo_tot > 0 else np.nan
            for i in idx:                     # repli : rien d'autre → dernier CRSP prolongé (≤ 3 ans)
                if not np.isfinite(cap_classe[a, i]) and np.isfinite(cap_crsp_long[a, i]):
                    cap_classe[a, i] = cap_crsp_long[a, i]
                    source_cap["classe_crsp_prolonge"] = source_cap.get("classe_crsp_prolonge", 0) + 1
            if not np.isfinite(tot):
                tot = np.nansum([cap_classe[a, i] for i in idx]) or np.nan
            for i in idx:
                cap_firme[a, i] = tot
    source_cap["crsp_trimestres_rejetes"] = crsp_rejets
    # UN nœud par entreprise (audit A3) : plusieurs classes cotées (GOOG/GOOGL, NWS/NWSA, FOX/FOXA, UA/UAA) → la classe
    # la plus échangée garde le nœud avec la capitalisation de toutes les classes cotées ; les autres sont retirées
    # (sinon l'agent mise deux fois sur la même société et la paire occupe une place de voisin à corrélation ~1)
    fusion_classes = []
    for a in range(M):
        for cle_f, idx in par_firme.items():
            idx = [i for i in idx if membre[a, i] and np.isfinite(cap_classe[a, i])]
            if len(idx) < 2 or isinstance(cle_f, tuple):
                continue
            vol = np.array([np.nan_to_num(dv63[d_idx[a], i]) for i in idx])
            garde = idx[int(np.argmax(vol))]
            cap_classe[a, garde] = float(np.nansum([cap_classe[a, i] for i in idx]))
            for i in idx:
                if i != garde:
                    membre[a, i] = False
                    fusion_classes.append((str(mois[a]), tick[i], tick[garde]))
                    absences.append((str(mois[a]), sym_de.get((a, i), tick[i]), tick[i], "classe_fusionnee:" + tick[garde]))
    source_cap["classes_fusionnees_mois"] = len(fusion_classes)
    # actions PAR CLASSE des pages de garde SEC (Notes, 2009+) pour les sociétés à plusieurs classes : seules les
    # classes comptées par S&P (classes_actions.csv : Berkshire A × 1 500 + B, Tyson A, Alphabet A + C…) ; prioritaire
    # sur CRSP et sur la part de classe (audit N2 : Berkshire −20 %, Tyson absente)
    ca_p = chemin("donnees", "derive", "actions_classes.parquet")
    tc_p = chemin("donnees", "brut", "sp500", "classes_actions.csv")
    source_cap["classes_sec"] = 0
    if os.path.exists(ca_p) and os.path.exists(tc_p):
        tc = pd.read_csv(tc_p, comment="#")
        acl = pd.read_parquet(ca_p).dropna(subset=["classe"])
        acl["cik"] = acl["cik"].astype(int)
        acl["accepted"] = pd.to_datetime(acl["accepted"], errors="coerce")
        acl["ddate"] = pd.to_datetime(acl["ddate"].astype(str), format="%Y%m%d", errors="coerce")
        for cik_c, g_t in tc.groupby("cik"):
            g_a = acl[acl["cik"] == int(cik_c)]
            if g_a.empty:
                continue
            depots = []
            for _adsh, g_d in g_a.groupby("adsh"):
                g_d = g_d.sort_values("ddate").drop_duplicates("classe", keep="last")
                vals = dict(zip(g_d["classe"], g_d["valeur"]))
                tot, ok_ = 0.0, True
                for r_ in g_t.itertuples():
                    noms_ = [r_.classe] + ([x for x in str(r_.alias).split(";") if x and x != "nan"])
                    v_ = next((vals[x] for x in noms_ if x in vals), None)
                    if v_ is None:
                        ok_ = False
                        break
                    tot += float(v_) * float(r_.facteur)
                if ok_ and tot > 0:
                    depots.append((g_d["accepted"].iloc[0], g_d["ddate"].max(), tot))
            if not depots:
                continue
            depots.sort()
            acc_ = np.array([d_[0] for d_ in depots], dtype="datetime64[ns]")
            for a in range(M):
                for i in par_firme.get(int(cik_c), []):
                    if not membre[a, i]:
                        continue
                    q = int(np.searchsorted(acc_, np.datetime64(dates_dec[a]), side="left") - 1)
                    if q < 0 or (dates_dec[a] - pd.Timestamp(depots[q][0])).days > 460:
                        continue
                    kd = d_idx[a]
                    kf = k_de(depots[q][1])
                    c_ = brut(i, kd) * depots[q][2] * vrais_entre(i, kf, kd) if kf >= 0 else np.nan
                    # dépôt « par classe » périmé : après une fusion ou une conversion, les nouveaux dépôts n'ont plus
                    # toutes les classes de la table (filtre ok_ ci-dessus) et l'ancien total était reporté 460 jours
                    # (WBD 2022-08 → 2023-05 : actions de Discovery, 4,7 Md$ au lieu de 23 ; section C, 08/12/2026) :
                    # ignoré s'il a plus de 100 jours et vaut moins de la moitié de la capitalisation SEC récente
                    if np.isfinite(c_) and np.isfinite(cap_firme[a, i]) and c_ < 0.5 * cap_firme[a, i] \
                            and (dates_dec[a] - pd.Timestamp(depots[q][0])).days > 100:
                        continue
                    if np.isfinite(c_) and c_ > 0:
                        cap_classe[a, i] = c_
                        cap_firme[a, i] = max(cap_firme[a, i], c_) if np.isfinite(cap_firme[a, i]) else c_
                        source_cap["classes_sec"] += 1
    fus_map = {}
    for m_, t_i, t_g in fusion_classes:
        fus_map.setdefault([str(x_) for x_ in mois].index(m_), {})[ti[t_i]] = ti[t_g]
    sans_cap = membre & ~np.isfinite(cap_classe)
    # nombre d'actions implicite de la classe, en unités d'aujourd'hui (vrais splits) : base de l'émission d'actions,
    # cohérente avec les capitalisations (une série SEC dans une autre unité donnait +100 000 000 % à Coca-Cola)
    act_impl = np.full((M, N), np.nan)
    for i in range(N):
        if membre[:, i].any():
            bd = np.array([brut(i, k) for k in d_idx])
            ad = np.array([apres(cum_v, i, k) for k in d_idx])
            with np.errstate(all="ignore"):
                act_impl[:, i] = cap_classe[:, i] / bd * ad
    for a, i in zip(*np.where(sans_cap)):
        y = tick[i]
        c_ = cik_de.get(y)
        cause = "pas_de_cik" if c_ is None else ("cik_sans_comptes_sec" if c_ not in cj else "capitalisation_impossible")
        absences.append((str(mois[a]), sym_de.get((a, i), y), y, cause))
    ab = pd.DataFrame(absences, columns=["mois", "symbole", "cle", "cause"])
    ab.to_csv(chemin("donnees", "derive", "absences_membres.csv"), index=False)
    if verbose:
        r_ = ab[(ab["mois"] >= "2010-01") & (ab["mois"] <= "2022-12")]
        print("   absences 2010–2022 (membres-mois) : %s" % r_["cause"].value_counts().to_dict(), flush=True)
    dispo = membre & np.isfinite(cap_classe) & (cap_classe > 0)
    # contrôle automatique : aucun CIK en double parmi les nœuds d'un même mois
    cik_double = 0
    for a in range(M):
        cs_ = [cik_de.get(tick[i]) for i in np.where(dispo[a])[0]]
        cs_ = [c_ for c_ in cs_ if c_ is not None]
        cik_double += len(cs_) - len(set(cs_))
    source_cap["cik_en_double"] = cik_double
    if verbose:
        print("   contrôle : %d CIK en double (doit être 0) ; %d classe-mois fusionnées" % (cik_double, len(fusion_classes)),
              flush=True)
    # coefficient de flottant (audit N2) : flottant publié / capitalisation de l'entreprise, connu au dépôt du 10-K et
    # gardé jusqu'au suivant (≤ 15 mois), borné à [5 %, 100 %] ; inconnu → 1. S&P pondère par le flottant : sans lui,
    # Amazon, Walmart, Alphabet (actionnaires fondateurs) étaient surpondérés
    flottant = np.ones((M, N), np.float32)
    with np.errstate(all="ignore"):
        # coefficient à date unique quand les actions du jour du flottant sont connues ; sinon ancien rapport au jour
        f_brut = np.where(np.isfinite(f_meme), f_meme, cap_fl / cap_firme)
    source_cap["flottant_meme_date"] = int(np.isfinite(f_meme).sum())
    # flottant publié dans une mauvaise unité (audit v5 P1 : Gallagher 10,4 M$ au lieu de 10,4 Md$, Electronic Arts
    # 28 000 $, CSX 0,37 Md$) : un coefficient hors de [0,3 ; 1,05] est essayé ×1 000 puis ×1 000 000 ; s'il reste
    # invraisemblable, le flottant est INCONNU (→ 1, comme S&P pour la plupart des sociétés) — jamais un plancher à 5 %
    f_ok = np.full_like(f_brut, np.nan)
    for ech in (1.0, 1e3, 1e6):
        v_ = f_brut * ech
        # borne basse 0,1 (11/12/2026) : un vrai flottant bas (AutoNation 2012-2014 ≈ 0,21, ESL ; Citigroup 2009-2010,
        # Trésor) était classé « erreur d'unité » puis « inconnu → 1 » ; les erreurs d'unité donnent ~0,001 ou ~1e-6.
        # Entre 0,1 et 0,3, le plancher de 0,3 ci-dessous s'applique (comportement d'avant la correction de date)
        prend = np.isnan(f_ok) & np.isfinite(v_) & (v_ >= 0.1) & (v_ <= 1.05)
        f_ok[prend] = v_[prend]
    flottant_corrige = int((np.isfinite(f_brut) & ~np.isfinite(f_ok)).sum() + (np.isfinite(f_ok) & (np.abs(f_ok - f_brut) > 1e-9)).sum())
    f_brut = f_ok
    for i in range(N):
        dernier, age = np.nan, 99
        for a in range(M):
            v = f_brut[a, i]
            if np.isfinite(v) and v > 0:
                if not (np.isfinite(dernier) and abs(v - dernier) < 1e-9):
                    age = 0
                dernier = v
            else:
                age += 1
            if np.isfinite(dernier) and age <= 15:
                flottant[a, i] = float(np.clip(dernier, 0.3, 1.0))
    w_idx = np.where(dispo, cap_classe * flottant, 0.0)
    source_cap["flottant_corrige_ou_inconnu"] = flottant_corrige
    # contrôle automatique (audit v5 P1) : poids / part de capitalisation < 0,3 = flottant suspect
    with np.errstate(all="ignore"):
        part_cap = np.where(dispo, cap_classe, 0) / np.maximum(np.where(dispo, cap_classe, 0).sum(1, keepdims=True), 1)
        w_tmp = w_idx / np.maximum(w_idx.sum(1, keepdims=True), 1e-12)
        rapport_ = np.where(dispo & (part_cap > 0), w_tmp / part_cap, np.nan)
    source_cap["alerte_poids_sur_cap_inf_0_3"] = int(np.nansum(rapport_ < 0.3))
    if verbose:
        print("   contrôle flottant : %d entreprises-mois avec poids / capitalisation < 0,3 (doit être 0)"
              % source_cap["alerte_poids_sur_cap_inf_0_3"], flush=True)
    w_idx = w_idx / np.maximum(w_idx.sum(1, keepdims=True), 1e-12)

    # ---- rendements (verrou du test)
    fa = fin_autorisee(cfg)
    ret = np.full((M, N), np.nan)
    bench = np.full(M, np.nan)
    cash = np.full(M, np.nan)
    # ouverture de l'indice : la valeur « open » publiée de ^SP500TR reprend surtout les clôtures de la veille (calculée à
    # 9 h 30, avant que la plupart des actions aient coté) et ignore le saut d'ouverture (1er nov. 2011 : −0,2 % publié
    # pour −2,8 % sur la journée). On prend la clôture officielle de la veille × le saut d'ouverture réellement négocié
    # de SPY (DEC-72) ; repli sur l'ouverture publiée si SPY manque.
    trc = M_["sp_tr"]["c"].reindex(jours)
    if "spy" in M_:
        spy = M_["spy"].reindex(jours)
        sp_o = (trc.shift(1) * spy["o"] / spy["c"].shift(1)).values
        sp_o = np.where(np.isfinite(sp_o), sp_o, M_["sp_tr"]["o"].reindex(jours).values)
    else:
        sp_o = M_["sp_tr"]["o"].reindex(jours).values
    irx = M_["irx"]["c"].reindex(jours).ffill().values
    for a in range(M - 1):
        m_ret = mois[a] + 1
        if fa is not None and m_ret > fa:
            continue
        e1, e2 = e_idx[a], e_idx[a + 1]
        o1, o2 = Ov[e1], Ov[e2]
        r = o2 / o1 - 1.0
        # titre disparu pendant le mois : sortie à la dernière clôture connue avant e2
        manq = np.isfinite(o1) & ~np.isfinite(o2)
        for i in np.where(manq)[0]:
            c = Cv[e1:e2, i]
            ok = np.where(np.isfinite(c))[0]
            r[i] = c[ok[-1]] / o1[i] - 1.0 if len(ok) else 0.0
        ret[a] = r
        bench[a] = sp_o[e2] / sp_o[e1] - 1.0
        cash[a] = (1 + irx[d_idx[a]] / 100.0) ** (1 / 12) - 1.0

    # ---- T-02 : signaux de prix (cours ≤ d_m)
    lr = np.log(Cv[1:] / Cv[:-1])
    lr = np.vstack([np.full((1, N), np.nan), lr])
    spc = M_["sp_tr"]["c"].reindex(jours).values
    lsp = np.r_[np.nan, np.log(spc[1:] / spc[:-1])]
    Fp = {k: np.full((M, N), np.nan) for k in PRIX_COLS}
    hist12 = np.zeros((M, N), bool)
    for a in range(M):
        d = d_idx[a]
        def ret_entre(j0, j1):
            if j0 < 0:
                return np.full(N, np.nan)
            return Cv[j1] / Cv[j0] - 1.0
        Fp["mom_1"][a] = ret_entre(d - 21, d)
        Fp["mom_3"][a] = ret_entre(d - 63, d)
        Fp["mom_6_1"][a] = ret_entre(d - 126, d - 21)
        Fp["mom_12_1"][a] = ret_entre(d - 252, d - 21)
        w1 = lr[max(d - 20, 0):d + 1]
        w12 = lr[max(d - 251, 0):d + 1]
        s12 = lsp[max(d - 251, 0):d + 1]
        n12 = np.isfinite(w12).sum(0)
        hist12[a] = n12 >= 200
        with np.errstate(all="ignore"):
            Fp["vol_1m"][a] = np.nanstd(w1, 0)
            Fp["vol_12m"][a] = np.nanstd(w12, 0)
            Fp["max_1m"][a] = np.nanmax(w1, 0)
            x = np.where(np.isfinite(w12), w12, np.nan)
            mx = np.nanmean(x, 0)
            sm = np.nanmean(s12)
            cov = np.nanmean((x - mx) * (s12[:, None] - sm), 0)
            var = np.nanvar(s12)
            b = cov / var
            Fp["beta_12m"][a] = b
            res = x - mx - b * (s12[:, None] - sm)
            Fp["idio_12m"][a] = np.nanstd(res, 0)
            Fp["skew_12m"][a] = np.nanmean(((x - mx) / np.nanstd(x, 0)) ** 3, 0)
            Fp["haut_52s"][a] = Cv[d] / np.nanmax(Cv[max(d - 251, 0):d + 1], 0)
            Fp["liquidite"][a] = np.log1p(dv63[d])
        for k in ("vol_12m", "beta_12m", "idio_12m", "skew_12m"):
            Fp[k][a][n12 < 120] = np.nan

    # ---- outils fondamentaux (T-01, T-07, T-08, T-09, T-13, T-14)
    def par_entite(Xc):
        out = np.full((M, N), np.nan)
        for y, cik in cik_de.items():
            if cik in cj:
                out[:, ti[y]] = Xc[:, cj[cik]]
        return out
    E = {k: par_entite(v) for k, v in F.items()}
    Ean = {k: par_entite(v) for k, v in F_an.items()}
    capf = cap_firme
    with np.errstate(all="ignore"):
        dette = np.nan_to_num(E["dlt"]) + np.nan_to_num(E["dct"]) + np.nan_to_num(E["stb"])
        dette = np.where(np.isfinite(E["dlt"]) | np.isfinite(E["dct"]) | np.isfinite(E["stb"]), dette, np.nan)
        tresor = np.nan_to_num(E["cash"])
        ev = capf + np.nan_to_num(dette) - tresor
        ev = np.where(ev > 0, ev, np.nan)
        ebitda = E["oi"] + E["da"]
        fcf = E["cfo"] - np.nan_to_num(E["capex"]) - np.nan_to_num(E["sbc"])
        fcf0 = E["cfo"] - np.nan_to_num(E["capex"])
        gp = np.where(np.isfinite(E["gp"]), E["gp"], E["rev"] - E["cor"])
        liab = np.where(np.isfinite(E["liab"]), E["liab"], E["lse"] - E["eq"])
        nd = np.nan_to_num(dette) - tresor
        Ff = {
            "taille": np.log(capf),
            "bm": E["eq"] / capf, "ep": E["ni"] / capf, "sp": E["rev"] / capf, "cfp": E["cfo"] / capf,
            "ebitda_ev": ebitda / ev, "ebit_ev": E["oi"] / ev, "fcf_ev": fcf / ev, "fcf_ev_avant_sbc": fcf0 / ev,
            # dette nette / EBITDA : un EBITDA négatif est classé comme la pire situation
            # EBITDA ≤ 0 : ratio sans sens → manquant, signalé par le drapeau « ebitda_negatif » (audit B1)
            "dette_nette_ebitda": np.where(ebitda > 0, nd / ebitda, np.nan),
            "dette_nette_actifs": nd / E["assets"],
            "couverture_interets": np.clip(np.where(E["int"] > 0, E["oi"] / E["int"], np.nan), -100, 100),
            # hors dettes de location : comparable avant / après ASC 842 (2019 : les loyers entrent au bilan)
            "levier": (liab - np.nan_to_num(E["loyers"])) / E["assets"],
            "gp_actifs": gp / E["assets"], "marge_op": E["oi"] / E["rev"], "roe": np.where(E["eq"] > 0.02 * E["assets"], E["ni"] / E["eq"], np.nan),
            "cfo_actifs": E["cfo"] / E["assets"], "conversion_fcf": np.where(ebitda > 0, fcf / ebitda, np.nan),
            "accruals": (E["ni"] - E["cfo"]) / E["assets"],
            "non_monetaire": np.abs(E["ni"] - E["oi"]) / np.abs(E["rev"]),
            "croissance_ca": np.where(Ean["rev"] > 0, E["rev"] / Ean["rev"] - 1, np.nan),
            "croissance_actifs": np.where(Ean["assets"] > 0, E["assets"] / Ean["assets"] - 1, np.nan),
            "emission_actions": np.vstack([np.full((12, N), np.nan), act_impl[12:] / act_impl[:-12] - 1]),
            "capex_actifs": E["capex"] / E["assets"],
            "acceleration_ca": par_entite(ACC), "effet_ciseaux": par_entite(CIS),
            "marge_brute": gp / E["rev"], "stabilite_marge": par_entite(MB_STAB),
            "sga_ca": E["sga"] / E["rev"], "rd_ca": np.nan_to_num(E["rd"]) / E["rev"],
            "revenus_differes_ca": E["defrev"] / E["rev"],
            # ajouts du 13/11/2026 (plan §3.2 dette, engagements hors bilan, qualité des bénéfices ; §6 canaux ; §7)
            "dette_a_refinancer_24m": (np.nan_to_num(E["dette_12m"]) + np.nan_to_num(E["dette_an2"]))
            / np.where(dette > 0, dette, np.nan) * np.where(np.isfinite(E["dette_12m"]), 1, np.nan),
            "credit_disponible_actifs": E["credit_dispo"] / E["assets"],
            "engagements_achat_ca": E["engag_achat"] / E["rev"],
            # DEC-92 : part des engagements fixes qui ne peut pas être annulée (achats non annulables / achats + loyers)
            "part_non_annulable": E["engag_non_annul"] / np.where(
                (np.nan_to_num(E["engag_achat"]) + np.nan_to_num(E["loyers_futurs"])) > 0,
                np.nan_to_num(E["engag_achat"]) + np.nan_to_num(E["loyers_futurs"]), np.nan),
            "loyers_ca": E["loyers"] / E["rev"],
            "depreciations_actifs": E["imp"] / E["assets"],
            "restructuration_ca": E["restr"] / E["rev"],
            "carnet_ca": E["carnet"] / E["rev"],
            "goodwill_actifs": E["goodwill"] / E["assets"],
            "rachats_capitalisation": np.abs(E["buyb"]) / capf,      # signe variable selon le déposant
            "rendement_dividende": np.abs(E["div"]) / capf,
            "publicite_ca": E["adv"] / E["rev"],
            "carburant_couts": E["fuel"] / E["cor"],
            "stocks_actifs": E["stocks"] / E["assets"],
            "depots_actifs": E["depots"] / E["assets"],
            "pertes_latentes_fonds_propres": (np.nan_to_num(E["afs_pertes"]) + np.clip(np.nan_to_num(E["htm"])
                                              - np.nan_to_num(E["htm_jv"]), 0, None))
            / np.where(E["eq"] > 0, E["eq"], np.nan)
            * np.where(np.isfinite(E["afs_pertes"]) | np.isfinite(E["htm_jv"]), 1, np.nan),
        }
    # bornes de vraisemblance : hors bornes → manquant (une valeur fausse reste un rang faux) ; comptées dans meta
    BORNES = {"emission_actions": (-0.9, 10), "croissance_ca": (-0.95, 10), "croissance_actifs": (-0.95, 10),
              "roe": (-5, 5), "marge_op": (-10, 1), "marge_brute": (-10, 1), "rendement_dividende": (0, 0.5),
              "rachats_capitalisation": (0, 0.5), "levier": (0, 5), "sga_ca": (0, 10), "rd_ca": (0, 10),
              "capex_actifs": (-0.01, 2), "bm": (-10, 50), "sp": (0, 100)}
    hors_bornes = {}
    for k_, (lo, hi) in BORNES.items():
        v_ = Ff[k_]
        hb = np.isfinite(v_) & ((v_ < lo) | (v_ > hi))
        hors_bornes[k_] = int(hb.sum())
        Ff[k_] = np.where(hb, np.nan, v_)
    # comptes complets : résultat, bilan et flux de trésorerie publiés
    a_comptes = np.isfinite(E["rev"]) & np.isfinite(E["assets"]) & np.isfinite(E["ni"]) & np.isfinite(E["cfo"]) \
        & np.isfinite(E["eq"])
    a_famille = {"a_marge_brute": np.isfinite(gp), "a_ebitda": np.isfinite(ebitda), "a_dette": np.isfinite(dette),
                 "ebitda_negatif": np.isfinite(ebitda) & (ebitda <= 0)}

    # ---- secteurs DATÉS (DEC-67) : code SIC du dernier 10-K déposé avant la décision (en-têtes SRAF), regroupé en
    # 49 secteurs Fama-French ; à défaut d'en-tête, code SIC actuel de la SEC (repli signalé dans les métadonnées)
    from ig.donnees import entetes as ent
    tab49 = ent.ff49()
    ent_df = pd.read_parquet(ent.SORTIE) if os.path.exists(ent.SORTIE) else ent.construire(set(ciks))
    sic_t, ville_t, etat_t, cp_t = ent.connus_a(ent_df, ciks, dates_dec, avec_cp=True)
    sic_actuel = _sic(dossier_sec, ciks)
    secteur = np.full((M, N), -1, int)
    sic_v = np.full((M, N), np.nan)
    repli_sic = 0
    for y, cik in cik_de.items():
        if cik not in cj:
            continue
        col = sic_t[cik].values if cik in sic_t else np.full(M, np.nan)
        for a in range(M):
            v = col[a]
            if not np.isfinite(v):
                try:
                    v = float(sic_actuel.get(cik, "") or "nan")
                    repli_sic += 1
                except ValueError:
                    v = np.nan
            secteur[a, ti[y]] = ent.sic_vers_ff49(v, tab49) - 1 if np.isfinite(v) else -1
            sic_v[a, ti[y]] = v
    # secteurs de moins de 10 membres dans le mois → grand secteur Fama-French à 12 classes (code 100 + n) : les rangs
    # « dans le secteur » et l'arête « même secteur » n'ont pas de sens sur 1 à 3 entreprises (audit B3)
    secteur49 = secteur.copy()        # FF49 d'origine : les expositions sectorielles portent sur les 49 portefeuilles
    tab12 = ent.ff_table(12)
    secteurs_fusionnes = 0
    for a in range(M):
        cnt = pd.Series(secteur[a][dispo[a] & (secteur[a] >= 0)]).value_counts()
        petits = set(cnt[cnt < 10].index)
        for i in np.where(dispo[a] & np.isin(secteur[a], list(petits)))[0]:
            v_ = sic_v[a, i]
            f12 = next((n_ for lo_, hi_, n_ in tab12 if np.isfinite(v_) and lo_ <= v_ <= hi_), 12)  # 12 = Other
            secteur[a, i] = 100 + f12 - 1
            secteurs_fusionnes += 1

    # ---- rangs
    cols = PRIX_COLS + FOND_COLS + [c + "_sect" for c in SECTEUR_NEUTRE] + DRAPEAUX
    X = np.zeros((M, N, len(cols)), np.float32)
    for a in range(M):
        av = dispo[a]
        for k, c in enumerate(PRIX_COLS):
            X[a, :, k] = _rang(Fp[c][a], av)
        for k, c in enumerate(FOND_COLS):
            X[a, :, len(PRIX_COLS) + k] = _rang(Ff[c][a], av)
        for k, c in enumerate(SECTEUR_NEUTRE):
            X[a, :, len(PRIX_COLS) + len(FOND_COLS) + k] = _rang_secteur(Ff[c][a], av, secteur[a])
        base = len(PRIX_COLS) + len(FOND_COLS) + len(SECTEUR_NEUTRE)
        X[a, :, base] = a_comptes[a] - 0.5
        X[a, :, base + 1] = hist12[a] - 0.5
        for k_, nom_ in enumerate(["a_marge_brute", "a_ebitda", "a_dette", "ebitda_negatif"]):
            X[a, :, base + 2 + k_] = a_famille[nom_][a] - 0.5
        X[a, ~av] = 0.0

    # ---- T-03 : corrélation résiduelle (12 mois de rendements quotidiens hors marché), k plus fortes
    k_corr = int(cfg["outils"]["k_correlation"])
    voisins = np.full((M, N, k_corr), -1, np.int32)
    poids_v = np.zeros((M, N, k_corr), np.float32)
    for a in range(M):
        d = d_idx[a]
        idx = np.where(dispo[a])[0]
        w = lr[max(d - 251, 0):d + 1][:, idx]
        s = lsp[max(d - 251, 0):d + 1]
        ok = np.isfinite(w).mean(0) > 0.8
        idx, w = idx[ok], w[:, ok]
        if len(idx) <= k_corr:                   # premiers mois : pas encore 12 mois de cours
            continue
        w = np.where(np.isfinite(w), w, 0.0)
        s = np.nan_to_num(s)
        b = (w * s[:, None]).sum(0) / max((s * s).sum(), 1e-12)
        res = w - s[:, None] * b
        res = (res - res.mean(0)) / np.maximum(res.std(0), 1e-12)
        cor = res.T @ res / len(res)
        np.fill_diagonal(cor, -np.inf)
        top = np.argsort(-cor, 1)[:, :k_corr]
        voisins[a, idx] = idx[top]
        poids_v[a, idx] = np.take_along_axis(cor, top, 1)

    # ---- T-09 / T-10 : concurrents (TNIC), technologie (brevets KPSS), ville du siège (groupe), tous datés
    from ig.donnees import aretes
    cik_ent = {}
    for y, cik in cik_de.items():
        if cik is not None:
            cik_ent.setdefault(int(cik), []).append(ti[y])
    # arêtes repérées sous l'ancien CIK d'une société réorganisée en holding (TNIC via GVKEY) : même entité
    from ig.donnees import predecesseurs
    for r in predecesseurs.charger().itertuples():
        if int(r.cik_nouveau) in cik_ent:
            cik_ent.setdefault(int(r.cik_ancien), []).extend(cik_ent[int(r.cik_nouveau)])
    # concurrents : année d'exercice y utilisable à partir du 1er juillet y+1
    tp = chemin("donnees", "derive", "tnic_paires.parquet")
    tn = pd.read_parquet(tp) if os.path.exists(tp) else aretes.tnic_paires(set(cik_ent))
    paires_an = {}
    for an, g in tn.groupby("annee"):
        ii, jj, ss = [], [], []
        for c1, c2, sc in zip(g["cik1"], g["cik2"], g["score"]):
            for i in cik_ent.get(int(c1), []):
                for j in cik_ent.get(int(c2), []):
                    ii.append(i)
                    jj.append(j)
                    ss.append(sc)
        paires_an[int(an)] = (np.array(ii, int), np.array(jj, int), np.array(ss, float))
    v_tnic = np.full((M, N, k_corr), -1, np.int32)
    p_tnic = np.zeros((M, N, k_corr), np.float32)
    for a in range(M):
        dd = dates_dec[a]
        an = dd.year - 1 if dd.month >= 7 else dd.year - 2
        an = min(an, max(paires_an)) if paires_an else an        # après 2023 : dernière année publiée
        if an not in paires_an or not len(paires_an[an][0]):
            continue
        ii, jj, ss = paires_an[an]
        sim = np.full((N, N), np.nan)
        sim[ii, jj] = ss
        v_tnic[a], p_tnic[a] = aretes.topk(sim, dispo[a], k_corr)
    # VTNIC (Fresard, Hoberg & Phillips 2020, 28/11/2026) : potentiel vertical ORIENTÉ tiré des 10-K, sans le seuil de
    # 10 % des ventes des Notes SEC ; score(i, j) = i en amont de j. « aval » de i = ses clients probables, « amont »
    # = ses fournisseurs probables ; k plus forts ; même datation que TNIC (exercice y utilisable au 1er juillet y+1)
    v_amont = np.full((M, N, k_corr), -1, np.int32)
    p_amont = np.zeros((M, N, k_corr), np.float32)
    v_aval, p_aval = v_amont.copy(), p_amont.copy()
    vp = chemin("donnees", "derive", "vtnic_paires.parquet")
    if os.path.exists(vp) or os.path.exists(chemin("donnees", "brut", "hoberg_phillips", "VertNetwork_10gran.zip")):
        if os.path.exists(vp):
            vt = pd.read_parquet(vp)
        else:
            vt = aretes.vtnic_paires(set(cik_ent))
            vt.to_parquet(vp, index=False)
        vt_an = {}
        for an, g in vt.groupby("annee"):
            ii, jj, ss = [], [], []
            for c1, c2, sc in zip(g["cik_amont"], g["cik_aval"], g["score"]):
                for i in cik_ent.get(int(c1), []):
                    for j in cik_ent.get(int(c2), []):
                        ii.append(i)
                        jj.append(j)
                        ss.append(sc)
            vt_an[int(an)] = (np.array(ii, int), np.array(jj, int), np.array(ss, float))
        for a in range(M):
            dd = dates_dec[a]
            an = dd.year - 1 if dd.month >= 7 else dd.year - 2
            an = min(an, max(vt_an)) if vt_an else an
            if an not in vt_an or not len(vt_an[an][0]):
                continue
            ii, jj, ss = vt_an[an]
            sim = np.full((N, N), np.nan)
            sim[ii, jj] = ss
            v_aval[a], p_aval[a] = aretes.topk(sim, dispo[a], k_corr)
            v_amont[a], p_amont[a] = aretes.topk(sim.T, dispo[a], k_corr)
    # technologie : brevets délivrés pendant les 5 ans qui finissent l'année précédant la décision
    pm_p = chemin("donnees", "derive", "permno_ticker.csv")
    ent_permno = {}
    if os.path.exists(pm_p):
        pm = pd.read_csv(pm_p)
        pm = pm[pm["statut"].isin(["ok", "ok_volume", "ok_classe", "ok_prix"])].dropna(subset=["permno"])
        ent_permno = {ti[t]: int(p) for t, p in zip(pm["ticker"], pm["permno"]) if t in ti}
    ent_permno.update({ti[k_]: p_ for k_, p_ in perm_fnspid.items() if k_ in ti})
    v_tech = np.full((M, N, k_corr), -1, np.int32)
    p_tech = np.zeros((M, N, k_corr), np.float32)
    kv_p = chemin("donnees", "derive", "kpss_vecteurs.parquet")
    if ent_permno:
        kv = pd.read_parquet(kv_p) if os.path.exists(kv_p) else None
        if kv is None or not set(ent_permno.values()) <= set(kv.attrs.get("permnos_demandes", kv["permno"].unique())):
            kv = aretes.kpss_vecteurs(set(ent_permno.values()))
            kv.attrs["permnos_demandes"] = sorted(int(x) for x in set(ent_permno.values()))
            kv.to_parquet(kv_p)
        permno_ents = {}
        for i, p_ in ent_permno.items():
            permno_ents.setdefault(p_, []).append(i)
        sim_an = {}
        for an, g in kv.groupby("annee_fin"):
            cpcs = {c: k for k, c in enumerate(g["cpc"].unique())}
            Vt = np.zeros((N, len(cpcs)), np.float32)
            for p_, c, n in zip(g["permno"], g["cpc"], g["n"]):
                for i in permno_ents.get(int(p_), []):
                    Vt[i, cpcs[c]] += n
            nrm = np.linalg.norm(Vt, axis=1, keepdims=True)
            # assez de brevets pour que la répartition par classe ait un sens (Northern Trust : 4 brevets en 5 ans
            # donnaient une similarité de 0,96 avec Apple) ; seuil réglable : config.yaml → brevets → min_brevets
            a_brevets = Vt.sum(1) >= int(cfg.get("brevets", {}).get("min_brevets", 20))
            Vt = Vt / np.maximum(nrm, 1e-12)
            S_ = Vt @ Vt.T
            S_[~a_brevets, :] = np.nan
            S_[:, ~a_brevets] = np.nan
            sim_an[int(an)] = S_
        for a in range(M):
            an = dates_dec[a].year - 1
            an = min(an, max(sim_an)) if sim_an else an
            if an in sim_an:
                v_tech[a], p_tech[a] = aretes.topk(sim_an[an], dispo[a], k_corr)
    # ---- actionnaires communs (13F, T-10) : paires calculées SANS filtre et gardées sur disque ; les filtres
    # (k, gérants indiciels) viennent de config.yaml → actionnaires_communs et ne servent qu'aux voisins.
    ac = cfg.get("actionnaires_communs", {})
    k_act = int(ac.get("k", k_corr))
    v_act = np.full((M, N, k_act), -1, np.int32)
    p_act = np.zeros((M, N, k_act), np.float32)
    pos_p = chemin("donnees", "derive", "positions_13f.parquet")
    paires_act = []
    detention = {}
    if os.path.exists(pos_p):
        from ig.donnees import treize_f
        pos = pd.read_parquet(pos_p)
        pos["i"] = pos["ticker"].map(ti)
        pos = pos.dropna(subset=["i"])
        pos["i"] = pos["i"].astype(int)
        indiciels = treize_f.gerants_indiciels()
        # gérants PASSIFS déduits des 13F (part active de Cremers & Petajisto < seuil, au moins min_titres membres) :
        # traités comme les indiciels nommés (audit C3 : Geode, Northern Trust, Norges… faisaient de l'arête un effet
        # de taille) ; réglages : config.yaml → actionnaires_communs
        seuil_pa = float(ac.get("part_active_max", 0.30))
        min_tit = int(ac.get("min_titres", 300))
        journal_passifs = []
        dates_d = pd.DatetimeIndex(jours[d_idx])
        detention = {}
        a_de_mois = {str(m_): a_ for a_, m_ in enumerate(mois)}
        courant = None
        for rd, g in pos.groupby("rdate"):
            # connu à la première décision ≥ date du portefeuille + 45 jours (délai légal de dépôt)
            a0 = int(np.searchsorted(dates_d.values, np.datetime64(rd + pd.Timedelta(days=45))))
            ar = a_de_mois.get(str(pd.Period(rd, "M")))
            if a0 >= M or ar is None:
                continue
            g = g[g["fdate"] <= dates_d[a0]]
            if fus_map.get(ar):           # classes fusionnées (A3) : positions comptées sur le nœud gardé
                g = g.assign(i=g["i"].map(lambda x: fus_map[ar].get(x, x)))
            pb = np.array([brut(i, d_idx[ar]) for i in range(N)])                 # cours brut au portefeuille
            v0 = g["actions"].values * pb[g["i"].values]
            ok0 = np.isfinite(v0) & (v0 > 0) & dispo[ar][g["i"].values]
            gg = pd.DataFrame({"gerant": g["gerant"].values[ok0], "i": g["i"].values[ok0], "v": v0[ok0]})
            passifs_q = set()
            if len(gg):
                gg = gg.groupby(["gerant", "i"], as_index=False)["v"].sum()
                gg["w"] = gg["v"] / gg.groupby("gerant")["v"].transform("sum")
                gg["d"] = np.abs(gg["w"] - w_idx[ar][gg["i"].values])
                gg["wi"] = w_idx[ar][gg["i"].values]
                ag = gg.groupby("gerant").agg(n=("i", "size"), d=("d", "sum"), wd=("wi", "sum"))
                pa_ = 0.5 * (ag["d"] + 1.0 - ag["wd"])                   # ½ Σ|w_g − w_idx| sur tous les membres
                est = (ag["n"] >= min_tit) & (pa_ < seuil_pa)
                passifs_q = set(ag.index[est].astype(int))
                journal_passifs.append(pd.DataFrame({"gerant": ag.index, "rdate": rd, "n_titres": ag["n"].values,
                                                     "part_active": pa_.values, "passif": est.values}))
            ind_q = indiciels | passifs_q
            pr = treize_f.fcap_trimestre(g, None, pb, cap_firme[ar], ind_q)
            # détention institutionnelle du trimestre (plan §6 canal « fonds et indices ») : part détenue, part des
            # gérants indiciels, nombre de gérants, concentration des détenteurs (Herfindahl)
            vv = treize_f.valeurs(g, pb, cap_firme[ar])   # même valorisation que la mesure FCAP (garde-fous)
            okv = np.isfinite(vv) & (vv > 0)
            gi_, vv = g["i"].values[okv], vv[okv]
            ind_ = np.isin(g["gerant"].values[okv], list(ind_q))
            tot_ = np.bincount(gi_, weights=vv, minlength=N)
            # positions 13F de la CLASSE / capitalisation de la classe ; > 100 % (ventes à découvert comptées deux
            # fois chez le prêteur et l'acheteur) plafonné à 100 % (Nagel 2005)
            det_q = {"part_institutionnelle": np.minimum(tot_ / cap_classe[ar], 1.0),
                     "part_indicielle": np.minimum(np.bincount(gi_, weights=vv * ind_, minlength=N) / cap_classe[ar],
                                                   1.0),
                     "_nb_detenteurs": np.bincount(gi_, minlength=N).astype(float),
                     "concentration_detenteurs": np.bincount(gi_, weights=(vv / np.maximum(tot_[gi_], 1)) ** 2,
                                                             minlength=N)}
            for k_, v_ in det_q.items():
                v_ = np.where(tot_ > 0, v_, np.nan)
                detention.setdefault(k_, {})[a0] = v_
            pr.insert(0, "rdate", rd)
            pr.insert(1, "mois_dispo", str(mois[a0]))
            paires_act.append(pr)
        par_mois = {p_["mois_dispo"].iat[0]: p_ for p_ in paires_act if len(p_)}
        for a in range(M):
            if str(mois[a]) in par_mois:
                courant = par_mois[str(mois[a])]
            if courant is not None:
                v_act[a], p_act[a] = treize_f.voisins(courant, dispo[a], N, k_act, bool(ac.get("avec_indiciels", False)))
        if paires_act:
            pa = pd.concat(paires_act, ignore_index=True)
            pa["ticker_i"] = np.array(tick)[pa["i"].values]
            pa["ticker_j"] = np.array(tick)[pa["j"].values]
            pa.to_parquet(chemin("donnees", "derive", "actionnaires_paires.parquet"), index=False)
        if journal_passifs:
            jp_ = pd.concat(journal_passifs, ignore_index=True)
            jp_.to_csv(chemin("donnees", "derive", "gerants_passifs.csv"), index=False)
            if verbose:
                q_ = jp_.groupby("rdate")["passif"].sum()
                print("   gérants passifs déduits des 13F par trimestre : médiane %d, %d distincts au total"
                      % (int(q_.median()), jp_.loc[jp_["passif"], "gerant"].nunique()), flush=True)
    # ville du siège (dernier 10-K déposé avant la décision) : groupe « même ville »
    ville = np.full((M, N), -1, int)
    codes_v = {}
    for y, cik in cik_de.items():
        if cik is None or cik not in ville_t:
            continue
        cv, ce = ville_t[cik].values, etat_t[cik].values
        for a in range(M):
            if isinstance(cv[a], str) and cv[a]:
                ville[a, ti[y]] = codes_v.setdefault(_norm_ville(cv[a]) + "|" + str(ce[a]), len(codes_v))
    # zone métropolitaine du siège (DEC-82, étape 7 : Parsons et al. 2020 raisonnent par zone économique, pas par
    # commune) : code postal daté du dernier 10-K → CBSA ; groupe « même zone métropolitaine »
    metro_cp = ent.metro_de_cp()
    metro = np.full((M, N), -1, int)
    codes_m = {}
    if metro_cp:
        for y, cik in cik_de.items():
            if cik is None or cik not in cp_t:
                continue
            cpv = cp_t[cik].values
            for a in range(M):
                mc = metro_cp.get(cpv[a]) if isinstance(cpv[a], str) else None
                if mc is not None:
                    metro[a, ti[y]] = codes_m.setdefault(mc, len(codes_m))
        if verbose:
            print("   zones métropolitaines du siège : %d ; entreprises-mois rattachées : %.1f %%"
                  % (len(codes_m), 100 * float((metro >= 0)[dispo].mean())), flush=True)
    # numéros de ville et de zone dans l'ORDRE ALPHABÉTIQUE des noms (auditeur-panneau, 09/12/2026 : attribués dans
    # l'ordre de parcours des entreprises, ils changeaient d'une reconstruction à l'autre — même regroupement)
    for tab_, codes_ in ((ville, codes_v), (metro, codes_m)):
        if codes_:
            rang_ = {c_: k_ for k_, c_ in enumerate(sorted(codes_, key=str))}
            table_ = np.array([rang_[c_] for c_ in sorted(codes_, key=codes_.get)])
            m_ = tab_ >= 0
            tab_[m_] = table_[tab_[m_]]
    groupes = np.stack([secteur, ville, metro], -1).astype(np.int32)       # [M,N,3] : FF49, ville, zone métro
    # ---- liens NOMMÉS des Notes SEC (T-10 / T-11, plan/09 §4) : relations orientées, visibles à l'acceptation du
    # dépôt, expirées si non republiées sous 15 mois. Poids : part des ventes publiée ; sinon 0,10 (la SEC n'oblige à
    # nommer un client qu'au-delà de 10 % des ventes : borne basse). k plus forts, puis plus récents.
    # (audit C2 / N6) banques prêteuses → colonne « banques_preteuses » (17 liens vers 4 banques : trop peu pour une
    # arête) ; « partenaires » réduits aux PARTICIPATIONS (mise en équivalence) : contreparties et parties liées
    # étaient surtout des banques agents
    # participations : trop rares pour une arête (1 à 7 liens par mois, audit v5 P7) → colonne participations_membres
    noms_rel = ["clients", "fournisseurs", "contrats"]
    particip_n = np.zeros((M, N), np.float32)
    banques_n = np.full((M, N), np.nan)
    # contreparties des 8-K « accord important » (1.01) et banques prêteuses (Notes + 8-K), données en main
    from ig.donnees import en_main
    banques_col, contrats_8k = en_main.banques_et_contrats(cik_ent, dates_dec, M, N)
    contrats_8k = contrats_8k.sort_values("accepted")
    ct_t = contrats_8k["accepted"].values.astype("datetime64[ns]")
    # 30 places (27/11/2026) : Walmart a jusqu'à 19 fournisseurs membres ; à k = 5, 21 % des liens clients
    # n'avaient pas leur arête fournisseurs inverse. Places inutilisées rognées plus bas.
    k_nom = int(cfg.get("liens_nommes", {}).get("k", k_corr))
    v_nom = {r_: np.full((M, N, k_nom), -1, np.int32) for r_ in noms_rel}
    p_nom = {r_: np.zeros((M, N, k_nom), np.float32) for r_ in noms_rel}
    age_nom = {r_: np.full((M, N, k_nom), np.nan, np.float32) for r_ in noms_rel}   # mois depuis le dépôt source
    # poids « à la SPLC » de Bloomberg (comparaison Bloomberg/OpenBB, 08/12/2026) pour clients / fournisseurs :
    # [part des revenus du fournisseur (publiée ; 0,0999 si la part n'est pas publiée), part des coûts du client
    # = part × CA du fournisseur ÷ coût des ventes du client, bornée à [0, 1]]
    splc = {r_: np.zeros((M, N, k_nom, 2), np.float16) for r_ in ("clients", "fournisseurs") if r_ in noms_rel}
    ln_p = chemin("donnees", "derive", "liens_nommes.parquet")
    if os.path.exists(ln_p):
        ln = pd.read_parquet(ln_p)
        # D1 / E14 (29/11) : liens clients / fournisseurs lus dans le texte des 10-K et des notes (Fino1, citation)
        lt_ = en_main.liens_texte()
        if len(lt_):
            ln = pd.concat([ln, lt_], ignore_index=True)
            if verbose:
                print("   liens du texte (D1 / E14) : %d (%s)" % (len(lt_), lt_["source"].value_counts().to_dict()),
                      flush=True)
        # part non publiée : 0,0999 = « au moins 10 % » (seuil de publication SEC), classée sous les parts publiées
        ln["poids"] = ln["part"].where(ln["part"].between(0, 1), np.nan).fillna(0.0999)
        # audit d'échantillon (29/11/2026) : part publiée < 5 % = pas un gros client (Kimco déclarait ses locataires à
        # 1,7-3 % de ses loyers → arêtes Walmart, Home Depot, Bed Bath & Beyond) ; seuil SEC = 10 %, 5-10 % gardés
        # (client passé sous le seuil que la société continue de nommer)
        ln = ln[~((ln["type"] == "client") & ln["part"].between(0, 0.05, inclusive="left"))]
        # fin d'un lien : un 10-K PLUS RÉCENT de la même société qui ne le cite plus (audit du 29/11 : Micron → Intel
        # restait 15 mois après le 10-K FY2017 qui ne citait plus Intel) ; dates des 10-K = dépôts présents dans les Notes
        nl_ = pd.read_parquet(chemin("donnees", "derive", "notes_liens.parquet"), columns=["cik", "accepted", "form"])
        nl_ = nl_[nl_["form"].isin(["10-K", "10-K/A"])].drop_duplicates(["cik", "accepted"])
        dix_k_ = {int(c_): np.sort(pd.to_datetime(g_["accepted"]).values.astype("datetime64[ns]"))
                  for c_, g_ in nl_.groupby("cik")}
        ln["accepted"] = pd.to_datetime(ln["accepted"]).dt.tz_localize(None)
        dates_d = pd.DatetimeIndex(jours[d_idx])
        for a in range(M):
            dd = dates_d[a]
            act = ln[(ln["accepted"] < dd) & (ln["accepted"] >= dd - pd.DateOffset(months=15))]
            # pas de « continue » si aucun lien des Notes (avant 2009) : les contrats 8-K (2004+) se traitent plus bas
            # (corrigé le 29/11/2026 : les contrats 2004–2009 étaient sautés ; sans effet à partir de 2010-06)
            nb_b = act[act["type"] == "banque"].groupby("cik")["cik_cible"].nunique()
            for c_, v_ in nb_b.items():
                for i_ in cik_ent.get(int(c_), []):
                    banques_n[a, i_] = v_
            # dernier état connu de chaque lien (le plus récent dépôt)
            act = act.sort_values("accepted").drop_duplicates(["type", "cik", "cik_cible"], keep="last")
            # lien non repris par le dernier 10-K déposé avant la décision → terminé
            dd64 = dd.to_datetime64()
            dernier_10k = np.array([dix_k_[int(c_)][np.searchsorted(dix_k_[int(c_)], dd64) - 1]
                                    if int(c_) in dix_k_ and np.searchsorted(dix_k_[int(c_)], dd64) > 0
                                    else np.datetime64("NaT") for c_ in act["cik"]], dtype="datetime64[ns]")
            acc_ = act["accepted"].values.astype("datetime64[ns]")
            act = act[~(~np.isnat(dernier_10k) & (dernier_10k > acc_))]
            cand = {r_: {} for r_ in noms_rel}

            def ajouter(r_, i_, j_, w_, t_):
                if dispo[a, i_] and dispo[a, j_] and i_ != j_:
                    old = cand[r_].setdefault(i_, {}).get(j_)
                    if old is None or (w_, t_) > old:
                        cand[r_][i_][j_] = (w_, t_)
            for r in act.itertuples():
                for i_ in cik_ent.get(int(r.cik), []):
                    for j_ in cik_ent.get(int(r.cik_cible), []):
                        t_ = r.accepted.value
                        if r.type == "client":
                            ajouter("clients", i_, j_, r.poids, t_)
                            ajouter("fournisseurs", j_, i_, r.poids, t_)
                        elif r.type == "participation":
                            particip_n[a, i_] += 1
                            particip_n[a, j_] += 1
            # contrats importants (8-K 1.01) des 15 derniers mois ; force = nombre d'accords mentionnant la paire
            # + log(1 + montant en M$) quand Fino1 l'a lu avec une citation vérifiée (DEC-97)
            ok_c = (ct_t < dd.to_datetime64()) & (ct_t >= (dd - pd.DateOffset(months=15)).to_datetime64())
            if ok_c.any():
                for (c1, c2), g_c in contrats_8k[ok_c].groupby(["cik", "cik_cible"]):
                    nb, t_c = float(len(g_c)) + float(np.log1p(g_c["montant_usd"].sum() / 1e6)), g_c["accepted"].max().value
                    for i_ in cik_ent.get(int(c1), []):
                        for j_ in cik_ent.get(int(c2), []):
                            ajouter("contrats", i_, j_, nb, t_c)
                            ajouter("contrats", j_, i_, nb, t_c)
            for r_ in noms_rel:
                for i_, d_ in cand[r_].items():
                    top = sorted(d_.items(), key=lambda kv: kv[1], reverse=True)[:k_nom]
                    for q_, (j_, (w_, t_)) in enumerate(top):
                        v_nom[r_][a, i_, q_] = j_
                        p_nom[r_][a, i_, q_] = w_
                        if t_:
                            age_nom[r_][a, i_, q_] = (dd.value - t_) / 86400e9 / 30.44
                        if r_ in splc:
                            f_, c_ = (i_, j_) if r_ == "clients" else (j_, i_)       # fournisseur, client
                            part_ = float(min(max(w_, 0.0), 1.0))
                            with np.errstate(all="ignore"):
                                cout_ = part_ * E["rev"][a, f_] / E["cor"][a, c_]
                            splc[r_][a, i_, q_] = (part_, min(max(cout_, 0.0), 1.0) if np.isfinite(cout_) else 0.0)
    # ---- dirigeants communs (DEC-82, formulaires 3 / 4 / 5 de la SEC) : une même personne administrateur ou
    # dirigeant de deux membres ; rôle actif si un formulaire a été DÉPOSÉ dans les `validite_mois` mois avant la
    # décision ; force = nombre de personnes partagées, puis récence ; une « personne » liée à plus de
    # `max_entreprises` membres est une entité (fonds, holding) : écartée
    ins = cfg.get("inities", {})
    val_dir = pd.Timedelta(days=int(30.44 * float(ins.get("validite_mois", 18))))
    max_ent = int(ins.get("max_entreprises", 5))
    v_dir = np.full((M, N, k_nom), -1, np.int32)
    p_dir = np.zeros((M, N, k_nom), np.float32)
    age_dir = np.full((M, N, k_nom), np.nan, np.float32)
    personnes_ecartees = 0
    rp_ = chemin("donnees", "derive", "insiders_roles.parquet")
    if os.path.exists(rp_):
        ro_ = pd.read_parquet(rp_, columns=["cik_emetteur", "cik_personne", "depot"])
        ro_ = ro_[ro_["cik_emetteur"].isin(list(cik_ent))].sort_values("depot")
        t_ro = ro_["depot"].values.astype("datetime64[ns]")
        ecartees_ = set()
        for a in range(M):
            dd = pd.Timestamp(dates_dec[a])
            lo, hi = np.searchsorted(t_ro, (dd - val_dir).to_datetime64()), np.searchsorted(t_ro, dd.to_datetime64())
            act = ro_.iloc[lo:hi].drop_duplicates(["cik_emetteur", "cik_personne"], keep="last")
            par_p = {}
            for c_, pe_, dep_ in zip(act["cik_emetteur"], act["cik_personne"], act["depot"]):
                for i_ in cik_ent.get(int(c_), []):
                    if dispo[a, i_]:
                        d_ = par_p.setdefault(int(pe_), {})
                        d_[i_] = max(d_.get(i_, dep_), dep_)
            cand_ = {}
            for pe_, ents_ in par_p.items():
                if len(ents_) > max_ent:
                    ecartees_.add(pe_)
                    continue
                for i_ in ents_:
                    for j_ in ents_:
                        if i_ != j_:
                            n_, t_ = cand_.setdefault(i_, {}).get(j_, (0, pd.Timestamp(0)))
                            cand_[i_][j_] = (n_ + 1, max(t_, min(ents_[i_], ents_[j_])))
            for i_, d_ in cand_.items():
                top = sorted(d_.items(), key=lambda kv: kv[1], reverse=True)[:k_nom]
                for q_, (j_, (n_, t_)) in enumerate(top):
                    v_dir[a, i_, q_], p_dir[a, i_, q_] = j_, n_
                    age_dir[a, i_, q_] = (dd - t_).days / 30.44
        personnes_ecartees = len(ecartees_)
        if verbose:
            print("   dirigeants communs : %d entreprises-mois reliées ; %d « personnes » liées à plus de %d membres "
                  "écartées" % (int((v_dir[:, :, 0] >= 0).sum()), personnes_ecartees, max_ent), flush=True)
    # ---- arêtes événement (DEC-85, plan 09 §4 « Événement » et §5) : opération annoncée (8-K 1.01 de fusion, rachat,
    # scission), acquisition ou cession réalisée (2.01), fin d'un accord important (1.02), entre deux membres non
    # bancaires ; force = Σ 0,5^(âge en mois) des événements de la paire, retirée sous `seuil` ; dans les deux sens.
    # (« résultats publiés → voisins » n'est PAS une arête : le GNN lit déjà surprise_resultats et evt_resultats des
    # voisins clients / fournisseurs / TNIC, 00 §7.1)
    ev_cfg = cfg.get("evenements", {})
    seuil_ev = float(ev_cfg.get("seuil", 0.05))
    v_evt = np.full((M, N, k_nom), -1, np.int32)
    p_evt = np.zeros((M, N, k_nom), np.float32)
    age_evt = np.full((M, N, k_nom), np.nan, np.float32)
    morceaux_ev = []
    c8_ = chemin("donnees", "derive", "contreparties_8k.parquet")
    ce_ = chemin("donnees", "derive", "contreparties_8k_evenements.parquet")
    if os.path.exists(c8_):
        x_ = pd.read_parquet(c8_)
        morceaux_ev.append(x_[(~x_["banque"]) & x_["operation"] & (x_["item"] == "1.01")])
    if os.path.exists(ce_):
        x_ = pd.read_parquet(ce_)
        morceaux_ev.append(x_[~x_["banque"]])
    if morceaux_ev:
        ev_ = pd.concat(morceaux_ev, ignore_index=True)
        ev_["t"] = pd.to_datetime(ev_["acceptation"], errors="coerce", utc=True).dt.tz_localize(None)
        ev_ = ev_.dropna(subset=["t"])
        t_ev = ev_["t"].values.astype("datetime64[ns]")
        for a in range(M):
            dd = pd.Timestamp(dates_dec[a])
            age_m = (dd.to_datetime64() - t_ev) / np.timedelta64(1, "D") / 30.44
            ok = (age_m > 0) & (0.5 ** np.maximum(age_m, 0) >= seuil_ev)
            if not ok.any():
                continue
            cand_ = {}
            for c1, c2, am in zip(ev_["cik"].values[ok], ev_["cik_cible"].values[ok], age_m[ok]):
                for i_ in cik_ent.get(int(c1), []):
                    for j_ in cik_ent.get(int(c2), []):
                        if i_ == j_ or not (dispo[a, i_] and dispo[a, j_]):
                            continue
                        for u_, v_ in ((i_, j_), (j_, i_)):
                            w0, g0 = cand_.setdefault(u_, {}).get(v_, (0.0, np.inf))
                            cand_[u_][v_] = (w0 + 0.5 ** am, min(g0, am))
            for i_, d_ in cand_.items():
                top = sorted(d_.items(), key=lambda kv: kv[1][0], reverse=True)[:k_nom]
                for q_, (j_, (w_, g_)) in enumerate(top):
                    v_evt[a, i_, q_], p_evt[a, i_, q_], age_evt[a, i_, q_] = j_, w_, g_
        if verbose:
            print("   arêtes événement : %d événements entre membres ; %d entreprises-mois reliées"
                  % (len(ev_), int((v_evt[:, :, 0] >= 0).sum())), flush=True)
    # ---- FNSPID, nouvelles (DEC-87, T-16 couche 1, sans lire le texte) : un article est utilisable le LENDEMAIN de
    # sa parution ; symbole → entité avec le symbole affiché CE mois-là (préfixe de source et suffixe de sortie retirés)
    v_com = np.full((M, N, k_nom), -1, np.int32)
    p_com = np.zeros((M, N, k_nom), np.float32)
    age_com = np.full((M, N, k_nom), np.nan, np.float32)
    medias = {"articles_1m": np.full((M, N), np.nan), "attention_anormale": np.full((M, N), np.nan)}
    regime_fnspid = np.zeros(M, np.float32)
    fa_ = chemin("donnees", "derive", "fnspid_articles.parquet")
    if os.path.exists(fa_):
        def _sym_norm(x_):
            return re.sub(r"-\d{6}$", "", str(x_).split(":")[-1]).replace("-", ".").upper()
        art = pd.read_parquet(fa_, columns=["jour", "symbole", "url"])
        dd_ = pd.DatetimeIndex(dates_dec).values
        art["a"] = np.searchsorted(dd_, (art["jour"] + pd.Timedelta(days=1)).values, side="left")
        art = art[art["a"] < M]
        fin_fnspid = art["jour"].max()
        n_art = np.zeros((M, N))
        par_a = {}
        for a_, g_ in art.groupby("a"):
            sm_ = {}
            for i_ in range(N):
                sm_.setdefault(_sym_norm(sym_de.get((a_, i_), tick[i_])), i_)
            ii_ = g_["symbole"].astype(str).map(sm_)
            ok_ = ii_.notna().values
            par_a[a_] = (g_["url"].values[ok_], ii_.values[ok_].astype(int))
            np.add.at(n_art[a_], par_a[a_][1], 1)
        couvert_ = np.array([pd.Timestamp(d_) <= fin_fnspid + pd.Timedelta(days=31) for d_ in dates_dec])
        debut_ = min(par_a) if par_a else M
        # la couverture de FNSPID dépend de sa COLLECTE (Apple, Microsoft : aucun article avant 2020 / 2022 ; JPMorgan :
        # 2018–2020 seulement) : une entreprise n'est mesurée que si elle a ≥ 1 article chacun des 12 mois précédents
        for a in range(M):
            if not couvert_[a] or a - debut_ < 12:
                continue
            suivi_ = (n_art[a - 12:a] > 0).all(0) & dispo[a]
            medias["articles_1m"][a] = np.where(suivi_, np.log1p(n_art[a]), np.nan)
            moy_ = np.log1p(n_art[a - 12:a].mean(0))
            medias["attention_anormale"][a] = np.where(suivi_, np.log1p(n_art[a]) - moy_, np.nan)
            regime_fnspid[a] = float(((n_art[a] > 0) & dispo[a]).sum()) / max(dispo[a].sum(), 1)
        # co-mentions : articles citant 2 à 5 membres (au-delà : listes « 52-week highs », « biggest movers »)
        paires_a = {}
        for a_, (u_, i_) in par_a.items():
            d_ = pd.DataFrame({"u": u_, "i": i_}).drop_duplicates()
            n_ = d_.groupby("u")["i"].transform("size")
            d_ = d_[(n_ >= 2) & (n_ <= 5)]
            m_ = d_.merge(d_, on="u")
            m_ = m_[m_["i_x"] != m_["i_y"]]
            paires_a[a_] = m_.groupby(["i_x", "i_y"]).size()
        for a in range(M):
            cand_ = {}
            for r_ in (0, 1, 2):                                   # 3 derniers mois
                pa_ = paires_a.get(a - r_)
                if pa_ is None:
                    continue
                for (i_, j_), n_ in pa_.items():
                    if dispo[a, i_] and dispo[a, j_]:
                        n0, g0 = cand_.setdefault(i_, {}).get(j_, (0, r_))
                        cand_[i_][j_] = (n0 + n_, min(g0, r_))
            for i_, d_ in cand_.items():
                top = sorted(d_.items(), key=lambda kv: kv[1][0], reverse=True)[:k_nom]
                for q_, (j_, (n_, g_)) in enumerate(top):
                    v_com[a, i_, q_], p_com[a, i_, q_], age_com[a, i_, q_] = j_, n_, g_
        if verbose:
            print("   FNSPID : %d articles-symboles rattachés ; co-mentions : %d entreprises-mois ; fin %s"
                  % (int(n_art.sum()), int((v_com[:, :, 0] >= 0).sum()), fin_fnspid.date()), flush=True)
    K = max(k_corr, k_act, k_nom)                                            # k différents : complétés par −1

    def _k(v, p):
        return (np.pad(v, ((0, 0), (0, 0), (0, K - v.shape[2])), constant_values=-1),
                np.pad(p, ((0, 0), (0, 0), (0, K - p.shape[2]))))
    rel = [_k(v, p) for v, p in [(voisins, poids_v), (v_tnic, p_tnic), (v_tech, p_tech)]
           + [(v_nom[r_], p_nom[r_]) for r_ in noms_rel] + [(v_amont, p_amont), (v_aval, p_aval), (v_dir, p_dir), (v_evt, p_evt), (v_com, p_com), (v_act, p_act)]]
    # [M,N,9,K] : corrélation, TNIC, brevets, clients, fournisseurs, prêteurs, emprunteurs, partenaires, actionnaires
    # communs (toujours en dernier : l'explorateur y applique ses filtres)
    voisins = np.stack([v for v, _ in rel], 2)
    poids_v = np.stack([p for _, p in rel], 2)
    # places au-delà de la dernière utilisée (tous types, tous mois) : retirées (mémoire)
    util_ = np.where((voisins >= 0).reshape(-1, K).any(0))[0]
    K = int(util_.max()) + 1 if len(util_) else 1
    voisins, poids_v = voisins[..., :K], poids_v[..., :K]
    if verbose:
        print("   places de voisins : %d (liens nommés : k = %d ; max utilisé par type : %s)"
              % (K, k_nom, [int(((voisins[:, :, r_] >= 0).sum(-1)).max()) for r_ in range(voisins.shape[2])]),
              flush=True)
    # forces en RANG par type et par mois, dans ]0, 1] (plan 09 §3.3 : rangs par date ; la corrélation médiane
    # passait de 0,28 en 2010 à 0,47 en 2022) ; liens de force ≤ 0 retirés ; forces brutes gardées pour l'affichage
    nul = (voisins >= 0) & ~(poids_v > 0)
    voisins = np.where(nul, -1, voisins)
    poids_v_brut = np.where(voisins >= 0, poids_v, 0.0).astype(np.float32)
    poids_v = np.zeros_like(poids_v_brut)
    for a in range(M):
        for r_ in range(voisins.shape[2]):
            m_ = voisins[a, :, r_, :] >= 0
            w_ = poids_v_brut[a, :, r_, :][m_]
            if not len(w_):
                continue
            if np.ptp(w_) < 1e-9:
                rg = np.ones(len(w_))
            else:
                rg = pd.Series(w_).rank(method="average", pct=True).values
            tmp = np.zeros(m_.shape, np.float32)
            tmp[m_] = rg
            poids_v[a, :, r_, :] = tmp
    # attributs de temps des arêtes (09 §4) : ancienneté, variation du rang sur 12 mois, âge de l'information
    from ig.donnees import noeuds_annexes as na_
    age_v = np.full(voisins.shape, np.nan, np.float32)
    rel_noms_ = ["correlation", "tnic", "brevets"] + noms_rel + ["amont_vtnic", "aval_vtnic", "dirigeants_communs", "evenements", "co_mentions",
                                                    "actionnaires_communs"]
    for r_ in noms_rel:
        a_ = age_nom[r_][:, :, :voisins.shape[3]]
        age_v[:, :, rel_noms_.index(r_), :a_.shape[2]] = a_
    a_ = age_dir[:, :, :voisins.shape[3]]
    age_v[:, :, rel_noms_.index("dirigeants_communs"), :a_.shape[2]] = a_
    a_ = age_evt[:, :, :voisins.shape[3]]
    age_v[:, :, rel_noms_.index("evenements"), :a_.shape[2]] = a_
    a_ = age_com[:, :, :voisins.shape[3]]
    age_v[:, :, rel_noms_.index("co_mentions"), :a_.shape[2]] = a_
    attr_v = na_.attributs_aretes(voisins, poids_v, np.where(voisins >= 0, age_v, np.nan),
                                  extra={rel_noms_.index(r_): x_ for r_, x_ in splc.items()})
    couverture_aretes = {
        **{r_: float((v_nom[r_][:, :, 0] >= 0)[dispo].mean()) for r_ in noms_rel},
        "actionnaires": float((v_act[:, :, 0] >= 0)[dispo].mean()),
        "amont_vtnic": float((v_amont[:, :, 0] >= 0)[dispo].mean()), "aval_vtnic": float((v_aval[:, :, 0] >= 0)[dispo].mean()),
        "dirigeants_communs": float((v_dir[:, :, 0] >= 0)[dispo].mean()),
        "evenements": float((v_evt[:, :, 0] >= 0)[dispo].mean()),
        "co_mentions": float((v_com[:, :, 0] >= 0)[dispo].mean()),
        "tnic": float((v_tnic[:, :, 0] >= 0)[dispo].mean()), "technologie": float((v_tech[:, :, 0] >= 0)[dispo].mean()),
        "ville": float((ville >= 0)[dispo].mean()), "metro": float((metro >= 0)[dispo].mean()), "secteur": float((secteur >= 0)[dispo].mean())}

    # ---- caractéristiques OSAP (DEC-66), par PERMNO : rangs du mois, manquant = 0 + drapeau de présence
    osap_cols = []
    if ent_permno:
        import pyarrow.parquet as pq
        fo = chemin("donnees", "brut", "osap", "Firm Level Characteristics", "Predictors.parquet")
        noms = [c for c in pq.ParquetFile(fo).schema.names if c not in ("permno", "yyyymm") and not c.startswith("__")]
        t = pq.read_table(fo, filters=[("permno", "in", list(set(ent_permno.values()))),
                                        ("yyyymm", ">=", int(mois[0].strftime("%Y%m")))]).to_pandas()
        t["mois"] = pd.PeriodIndex(t["yyyymm"].astype(str), freq="M")
        couv = t[noms].notna().mean()
        # couverture mesurée sur la période utile (depuis premier_mois_attributs) ; seuil réglable, 0,7 par défaut (audit
        # v5 P4 : des signaux manquant pour la moitié des entreprises, que le drapeau a_osap ne signalait pas)
        # couverture mesurée sur l'ENTRAÎNEMENT seulement (2010-06 → entrainement_fin) : le choix des signaux ne dépend
        # ni de la validation ni du test (audit du 09/12/2026, I2)
        t_utile = t[(t["mois"] >= pd.Period(cfg["periodes"].get("premier_mois_attributs", "2010-06"), "M"))
                    & (t["mois"] <= pd.Period(cfg["periodes"]["entrainement_fin"], "M"))]
        couv = t_utile[noms].notna().mean() if len(t_utile) else couv
        seuil_osap = float(cfg["outils"].get("osap_couverture_min", 0.3))
        osap_cols = [c for c in couv.sort_values(ascending=False).index if couv[c] >= seuil_osap][:int(cfg["outils"].get(
            "osap_max", 80))]
        t = t.set_index(["mois", "permno"])
        ent_l = np.array(list(ent_permno.keys()))
        per_l = np.array([ent_permno[i] for i in ent_l])
        Xo = np.zeros((M, N, len(osap_cols) + 1), np.float32)
        osap_brut = {c: np.full((M, N), np.nan, np.float32) for c in osap_cols}
        for a, m in enumerate(mois):
            try:
                tm = t.loc[m]
            except KeyError:
                continue
            tm = tm.reindex(per_l)
            for k, c in enumerate(osap_cols):
                v = np.full(N, np.nan)
                v[ent_l] = tm[c].values
                Xo[a, :, k] = _rang(v, dispo[a])
                osap_brut[c][a] = v
            pres = np.zeros(N, bool)
            pres[ent_l] = tm[osap_cols].notna().any(axis=1).values
            Xo[a, :, -1] = (pres & dispo[a]) - 0.5
            Xo[a, ~dispo[a]] = 0.0
        X = np.concatenate([X, Xo], -1)
        cols = cols + ["osap_" + c for c in osap_cols] + ["a_osap"]

    # ---- attributs ajoutés le 13/11/2026 (ig/donnees/plus.py ; plan §3.2, §4, §6) : rangs du mois + drapeaux
    from ig.donnees import plus
    brut_m = np.full((M, N), np.nan)
    for a in range(M):
        ii_ = np.where(dispo[a])[0]
        brut_m[a, ii_] = [brut(i, d_idx[a]) for i in ii_]
    actions_m = cap_firme / brut_m
    brutes = {}
    # détention institutionnelle (13F) : dernier trimestre publié, report jusqu'au suivant
    for k_, par_a in detention.items():
        arr = np.full((M, N), np.nan)
        courant_ = None
        for a in range(M):
            if a in par_a:
                courant_ = par_a[a]
            if courant_ is not None:
                arr[a] = courant_
        brutes[k_] = arr
    if "part_institutionnelle" in brutes:
        brutes["nb_detenteurs"] = np.log1p(brutes.pop("_nb_detenteurs"))
        prev = np.full((M, N), np.nan)
        prev[3:] = brutes["part_institutionnelle"][:-3]
        brutes["flux_institutionnels_3m"] = brutes["part_institutionnelle"] - prev
    brutes.update(plus.evenements_8k(cik_ent, dates_dec, M, N))
    # pas de 8-K de résultats visible depuis 120 jours (T. Rowe Price annonce autrement) : dernier 10-Q / 10-K déposé
    jd = np.full((M, N), np.nan)
    ddv = dates_dec.values
    for cik_, ents_ in cik_ent.items():
        g_ = par_cik.get(cik_)
        if g_ is None:
            continue
        dep_ = np.sort(pd.to_datetime(g_["disponible"]).dropna().unique())
        k_ = np.searchsorted(dep_, ddv, side="left") - 1
        v_ = np.where(k_ >= 0, (ddv - dep_[np.maximum(k_, 0)]) / np.timedelta64(1, "D"), np.nan)
        for i_ in ents_:
            jd[:, i_] = v_
    jr_ = brutes["jours_depuis_resultats"]
    brutes["jours_depuis_resultats"] = np.where(jr_ <= 120, jr_, np.fmin(jr_, jd))
    fi = plus.finra(tick, dates_dec, M, N)
    brutes["vad_part_capital"] = fi.pop("_vad_actions") / actions_m
    brutes.update(fi)
    bv = plus.innovation(ent_permno, dates_dec, M, N)
    # entreprise sans PERMNO (absente de KPSS) : inconnu, pas « 0 brevet »
    sans_perm = np.array([i not in ent_permno for i in range(N)])
    bv["_brevets_nb"][:, sans_perm] = np.nan
    bv["_brevets_valeur_musd"][:, sans_perm] = np.nan
    brutes["brevets_12m"] = np.log1p(bv["_brevets_nb"])
    brutes["valeur_brevets_capitalisation"] = bv["_brevets_valeur_musd"] * 1e6 / cap_firme
    brutes.update(plus.notes(cik_ent, dates_dec, M, N))
    # influence (plan §3.2 « position dans le réseau ») : PageRank sur le graphe fournisseur → client du mois
    infl = np.full((M, N), np.nan)
    for a in range(M):
        vc = v_nom["clients"][a]
        src, dst = np.where(vc >= 0)
        if not len(src):
            continue
        W_ = np.zeros((N, N))
        W_[src, vc[src, dst]] = np.maximum(p_nom["clients"][a][src, dst], 1e-3)
        sortant = W_.sum(1, keepdims=True)
        P_ = np.divide(W_, sortant, out=np.zeros_like(W_), where=sortant > 0)
        noeuds = dispo[a]
        r_ = np.where(noeuds, 1.0 / max(noeuds.sum(), 1), 0.0)
        for _ in range(50):
            r_ = 0.15 / max(noeuds.sum(), 1) * noeuds + 0.85 * (r_ @ P_ + r_[sortant[:, 0] == 0].sum() / max(noeuds.sum(), 1) * noeuds)
        infl[a] = np.where(noeuds, r_ * noeuds.sum(), np.nan)
    brutes["influence_clients"] = infl
    # ---- données en main jusque-là non branchées (donnees/BASES_MANQUANTES.md, 🟡), module ig/donnees/en_main.py
    brutes.update(banques_col)
    brutes["participations_membres"] = np.where(dispo, particip_n, np.nan)              # banques prêteuses distinctes : Notes (membres ou non) + 8-K 1.01 / 2.03
    banque_ = (sic_v >= 6000) & (sic_v <= 6799)
    brutes.update(en_main.valorisation_pe(E, ev, ebitda, fcf, dette, tresor, dates_dec, banque_))
    sue_ = np.full((M, len(ciks)), np.nan)
    for j_, c_ in enumerate(ciks):
        g_ = par_cik.get(c_)
        if g_ is not None:
            sue_[:, j_] = en_main.sue_cik(g_, dates_dec)
    brutes["surprise_resultats"] = par_entite(sue_)
    pib_ = en_main._pib_millesimes(dates_dec)                                       # DEC-92 : canal cycle
    bvp_ = np.full((M, len(ciks)), np.nan)
    for j_, c_ in enumerate(ciks):
        g_ = par_cik.get(c_)
        if g_ is not None:
            bvp_[:, j_] = en_main.beta_ventes_pib(g_, dates_dec, pib_)
    brutes["beta_ventes_pib"] = par_entite(bvp_)
    brutes.update(en_main.regions(cik_ent, dates_dec, M, N))
    brutes.update(en_main.taux_variable(cik_ent, dates_dec, M, N))
    brutes.update(en_main.segments_et_derives(E, cik_ent, dates_dec, M, N))
    brutes.update(en_main.detenteurs(ti, dates_dec, M, N))
    brutes.update(en_main.annonces_indice(set(cik_ent), cik_ent, dates_dec, M, N))
    brutes.update(en_main.differenciation(cik_ent, dates_dec, M, N))
    brutes.update(en_main.lazy_prices(cik_ent, dates_dec, M, N))
    brutes.update(en_main.fluidite(cik_ent, dates_dec, M, N))                       # DEC-82
    brutes.update(en_main.inities(cik_ent, dates_dec, M, N, cap_firme,
                                  int(cfg.get("inities", {}).get("fenetre_jours", 182))))
    brutes.update(en_main.ritter(ent_permno, dates_dec, M, N))
    # âge : Ritter en priorité, Wikidata en repli (E7)
    _age_w = en_main.age_wikidata(cik_ent, dates_dec, M, N)
    brutes["age_entreprise"] = np.where(np.isfinite(brutes["age_entreprise"]), brutes["age_entreprise"], _age_w)
    brutes.update(medias)                                                          # DEC-87 (FNSPID)
    brutes.update(en_main.texte_10k(cik_ent, dates_dec, M, N))                     # DEC-95 (section 1 des 10-K)
    brutes.update(en_main.effectifs(E, cik_ent, dates_dec, M, N))                  # DEC-97 (canal main-d'œuvre)
    brutes.update(en_main.qcew(sic_v, brutes["effectifs_par_mdollar"], dates_dec, M, N))   # QCEW (08/12/2026)
    brutes.update(en_main.valeur_relative_tnic(Ff, paires_an, dates_dec, dispo, M, N))     # RV TNIC (08/12/2026)
    brutes.update(en_main.ppi(sic_v, brutes["qcew_croissance_salaire"], dates_dec, M, N))  # PPI BLS (08/12/2026)
    brutes.update(en_main.ftd(ti, dates_dec, cap_firme, M, N))                          # SEC FTD (08/12/2026)
    brutes.update(en_main.somme_des_parties(E, ev, secteur49, dispo, cik_ent, dates_dec, M, N))  # DEC-97 (T-07)
    brutes.update(en_main.regles_secteur(secteur49, dates_dec, M, N))                # DEC-97 (Federal Register)
    anx_etat, col_etat = na_.etat(cik_ent, dates_dec, dispo, E["rev"])             # DEC-97 (nœud État, USAspending)
    if col_etat is not None:
        brutes["contrats_federaux_ca"] = col_etat
    # expositions (bêtas 60 mois sur le passé) : rendement mensuel du mois a connu à la décision a
    R_m = np.full((M, N), np.nan)
    rm_m = np.full(M, np.nan)
    for a in range(1, M):
        R_m[a] = Cv[d_idx[a]] / Cv[d_idx[a - 1]] - 1
        rm_m[a] = spc[d_idx[a]] / spc[d_idx[a - 1]] - 1
    brutes.update(plus.expositions(R_m, rm_m, secteur49, dates_dec))
    brutes.update(rendements_voisins(voisins, poids_v, Fp["mom_1"], Fp["mom_12_1"]))      # plan du 09/12/2026
    brutes.update(retour_saison(Fp["mom_1"], R_m, secteur49, dispo))                      # recherche du 09/12/2026
    PLUS_COLS = [k_ for k_ in brutes if not k_.startswith("_")]
    drapeaux_plus = {"a_13f": "part_institutionnelle", "a_vad": "jours_couverture_vad", "a_notes_clients":
                     "concentration_clients", "a_ca_geo": "part_ca_hors_usa", "a_expositions": "expo_taux_10a",
                     "a_brevets": "brevets_12m",
                     # colonnes de voisins rares (clients 7 %, fournisseurs 4 %, brevets 40 %) : sans drapeau, l'absence
                     # (rang 0) se confondait avec le rang médian (relecteur-code, 09/12/2026)
                     "a_voisins_clients": "voisins_r1_clients", "a_voisins_fournisseurs": "voisins_r1_fournisseurs",
                     "a_voisins_brevets": "voisins_r1_brevets"}
    drapeaux_plus = {k_: v_ for k_, v_ in drapeaux_plus.items() if v_ in brutes}
    Xp = np.zeros((M, N, len(PLUS_COLS) + len(drapeaux_plus)), np.float32)
    for a in range(M):
        for k, c in enumerate(PLUS_COLS):
            Xp[a, :, k] = _rang(np.asarray(brutes[c][a], float), dispo[a])
        for k, (_dr, c) in enumerate(drapeaux_plus.items()):
            Xp[a, :, len(PLUS_COLS) + k] = np.isfinite(np.asarray(brutes[c][a], float)) - 0.5
        Xp[a, ~dispo[a]] = 0.0
    couverture_plus = {c: float(np.isfinite(np.asarray(brutes[c], float))[dispo].mean()) for c in PLUS_COLS}
    X = np.concatenate([X, Xp], -1)
    cols = cols + PLUS_COLS + list(drapeaux_plus)

    # ---- valeurs BRUTES de chaque attribut (avant rang), même ordre que X : pour l'affichage et les contrôles
    # seulement (le modèle ne lit que les rangs). Fichier séparé : donnees/derive/panneau_brut.npz
    src_brut = dict(Fp)
    src_brut.update(Ff)
    src_brut.update({c + "_sect": Ff[c] for c in SECTEUR_NEUTRE})
    src_brut.update({"osap_" + c: v_ for c, v_ in (osap_brut.items() if osap_cols else [])})
    src_brut.update({c: brutes[c] for c in PLUS_COLS})
    Xb = np.full((M, N, len(cols)), np.nan, np.float32)
    for k, c in enumerate(cols):
        if c in src_brut:
            v_ = np.asarray(src_brut[c], np.float64)
            Xb[:, :, k] = np.where(dispo & np.isfinite(v_), v_, np.nan)
    # ---- nettoyage des colonnes (audits B2 ter, B4), sur 2010 → FIN DE L'ENTRAÎNEMENT (2020-12) seulement : la liste des
    # colonnes ne doit pas dépendre de la validation (audit de l'architecte du 09/12/2026, I2) ; sans aucun rendement : vide à > 90 % (sauf
    # colonnes propres aux banques), constante, ou redondante (|corrélation de rang| > 0,95 : la version maison, qui
    # continue après la fin d'OSAP, est gardée)
    BANQUES = {"depots_actifs", "pertes_latentes_fonds_propres"}
    fin_entr_ = pd.Period(cfg["periodes"]["entrainement_fin"], "M")
    per_ = np.array([(pd.Period("2010-01", "M") <= m_ <= fin_entr_) for m_ in mois])
    dd_ = dispo[per_]
    retirees = {}
    for k, c in enumerate(cols):
        if c.startswith("a_") or c in DRAPEAUX:
            vals = X[per_][:, :, k][dd_]
            if np.ptp(vals) == 0:
                retirees[c] = "constante"
            continue
        manq = 1 - np.isfinite(Xb[per_][:, :, k][dd_]).mean()
        if manq > 0.90 and c not in BANQUES and c not in COLS_VOISINS:   # liens rares par nature (clients 6 %)
            retirees[c] = "vide à %.0f %%" % (100 * manq)
        elif np.ptp(X[per_][:, :, k][dd_]) == 0:
            retirees[c] = "constante"
    ech = np.where(per_)[0][::6]                                  # un mois sur six pour la corrélation
    Z = np.concatenate([X[a_][dispo[a_]] for a_ in ech], 0)
    restantes = [k for k, c in enumerate(cols) if c not in retirees and not c.startswith("a_") and c not in DRAPEAUX]
    C_ = np.corrcoef(Z[:, restantes].T)
    for x_ in range(len(restantes)):
        for y_ in range(x_ + 1, len(restantes)):
            cx, cy = cols[restantes[x_]], cols[restantes[y_]]
            if cx in retirees or cy in retirees or not np.isfinite(C_[x_, y_]) or abs(C_[x_, y_]) <= 0.95:
                continue
            perd = cx if (cx.startswith("osap_") and not cy.startswith("osap_")) else cy
            garde_ = cy if perd == cx else cx
            retirees[perd] = "redondante avec %s (%.2f)" % (garde_, C_[x_, y_])
    garde = [k for k, c in enumerate(cols) if c not in retirees]
    X = X[:, :, garde]
    Xb = Xb[:, :, garde]
    cols = [cols[k] for k in garde]
    if verbose:
        print("   colonnes retirées : %s" % retirees, flush=True)
    np.savez_compressed(chemin("donnees", "derive", "panneau_brut.npz"), Xb=Xb)

    # ---- contexte (nœuds facteurs économiques)
    ctx = np.zeros((M, len(CTX_COLS)), np.float32)
    vix = M_["vix"]["c"].reindex(jours).ffill().values
    tnx = M_["tnx"]["c"].reindex(jours).ffill().values
    eur = M_["eurusd"]["c"].reindex(jours).ffill().values
    for a in range(M):
        d = d_idx[a]
        g = lambda arr, k: arr[d] / arr[max(d - k, 0)] - 1.0  # noqa: E731
        pente = tnx - irx
        r1 = np.where(dispo[a], Fp["mom_1"][a], np.nan)
        ctx[a] = [g(spc, 21) * 10, g(spc, 63) * 5, g(spc, 252) * 2, np.nanstd(lsp[max(d - 20, 0):d + 1]) * 50,
                  vix[d] / 20 - 1, (vix[d] - vix[max(d - 21, 0)]) / 10, irx[d] / 5, tnx[d] / 5, pente[d] / 2,
                  (pente[d] - pente[max(d - 252, 0)]) / 2, g(eur, 252) * 5, np.nanstd(r1) * 10]
    # trou → dernière valeur connue à une décision ANTÉRIEURE (sans fuite), puis 0 seulement avant toute valeur (audit du
    # 09/12/2026 : nan_to_num seul transformait un manquant en 0, indiscernable d'un vrai 0 ; aucun cas après 2010)
    ctx = np.nan_to_num(pd.DataFrame(ctx).ffill().values.astype(np.float32))
    # macro telle que publiée à la date (ALFRED) : la valeur dont realtime_start ≤ décision < realtime_end
    ctx_cols = list(CTX_COLS)
    alf = chemin("donnees", "brut", "alfred")
    macro = [("UNRATE", "chomage", 10.0, False), ("UNRATE", "chomage_var12", 1.0, "diff"),
             ("CPIAUCSL", "inflation_12m", 0.1, "yoy"), ("INDPRO", "production_12m", 0.1, "yoy"),
             ("NFCI", "conditions_financieres", 1.0, False)]
    # DEC-82 étape 7 : indicateurs avancés de l'OCDE (CLI, amplitude ajustée, 100 = tendance), MILLÉSIMES ALFRED
    # seulement (le CLI est réécrit à chaque publication) ; aucun millésime avant le 17/07/2018 → 0 et cli_connu = 0
    macro += [(p_ + "LOLITOAASTSAM", "cli_" + n_, 2.0, "cli") for p_, n_ in
              (("USA", "usa"), ("CHN", "chine"), ("JPN", "japon"), ("DEU", "allemagne"), ("GBR", "royaume_uni"))]
    cli_connu = np.zeros(M, np.float32)
    cols_macro = []
    mois_dec_ = np.array([pd.Period(pd.Timestamp(d_), "M") for d_ in dates_dec])
    premier_attr_ = pd.Period(cfg["periodes"].get("premier_mois_attributs", "2010-06"), "M")
    for serie, nom, echelle_m, mode in macro:
        f = os.path.join(alf, serie + ".parquet")
        if not os.path.exists(f):
            continue
        v = pd.read_parquet(f)
        v["date"] = pd.to_datetime(v["date"])
        v["rs"] = pd.to_datetime(v["realtime_start"])
        v["re"] = pd.to_datetime(v["realtime_end"].replace("9999-12-31", "2262-01-01"))
        col = np.full(M, np.nan, np.float32)
        for a in range(M):
            dd = dates_dec[a]
            w = v[(v["rs"] <= dd) & (v["re"] > dd)].dropna(subset=["valeur"]).sort_values("date")
            if not len(w):
                continue
            x = w["valeur"].iloc[-1]
            if mode in ("yoy", "diff"):
                cible = w["date"].iloc[-1] - pd.DateOffset(years=1)
                avant = w[w["date"] <= cible]
                if not len(avant):
                    continue
                x0 = avant["valeur"].iloc[-1]
                x = (x / x0 - 1.0) * 100 if mode == "yoy" else x - x0
            if mode == "cli":
                x = x - 100.0
                cli_connu[a] = 1.0
            col[a] = x / echelle_m
        # audit du 09/12/2026 : un mois sans millésime valide (INDPRO 2016-03) gardait 0 ; il reprend la dernière valeur
        # publiée à une décision antérieure. Avant le premier millésime : 0 ET un drapeau « <nom>_connu » (NFCI : premier
        # millésime ALFRED le 25/05/2011, 11 mois à 0 sans drapeau ; le CLI a déjà cli_connu)
        connu = np.isfinite(col)
        col = pd.Series(col).ffill().fillna(0.0).values.astype(np.float32)
        cols_macro.append(col)
        ctx_cols.append(nom)
        if mode != "cli" and not connu[np.searchsorted(mois_dec_, premier_attr_):].all():
            cols_macro.append(pd.Series(connu).cummax().values.astype(np.float32))
            ctx_cols.append(nom + "_connu")
    if any(n_.startswith("cli_") for n_ in ctx_cols):
        cols_macro.append(cli_connu)
        ctx_cols.append("cli_connu")
    if cols_macro:
        ctx = np.concatenate([ctx, np.stack(cols_macro, 1)], 1).astype(np.float32)
    ctx_plus = plus.contexte(dates_dec)
    from ig.donnees import en_main as _em
    ctx_plus.update(_em.contexte_etat(dates_dec))
    ctx_plus.update(_em.contexte_gpr(dates_dec))                                     # DEC-82
    ctx_plus["regime_fnspid"] = regime_fnspid                                        # DEC-87 : fin de la source en 2023
    ctx_plus.update(_em.contexte_cape(dates_dec))                                    # DEC-89 : CAPE sans anticipation
    ctx = np.concatenate([ctx, np.stack(list(ctx_plus.values()), 1)], 1).astype(np.float32)
    ctx_cols += list(ctx_plus)
    # régimes de disponibilité des sources (audits D1 / D2) : part des membres du mois qui ont la donnée. Le réseau
    # voit quand une source apparaît (FINRA 2017-12, ASC 606 en 2018, ASC 842 en 2019) ou s'arrête (TNIC 2023,
    # OSAP 2024, KPSS 2025), au lieu d'apprendre la rupture comme un signal
    reg_cols, reg = [], []
    nd_ = np.maximum(dispo.sum(1), 1)
    for nom_, col_ in [("regime_vad", "vad_part_capital"), ("regime_loyers_asc842", "loyers_ca"),
                       ("regime_carnet_asc606", "carnet_ca"), ("regime_ca_geo", "part_ca_hors_usa"),
                       ("regime_13f", "part_institutionnelle")]:
        if col_ in cols:
            reg.append((np.isfinite(Xb[:, :, cols.index(col_)]) & dispo).sum(1) / nd_)
            reg_cols.append(nom_)
    if "a_osap" in cols:
        reg.append(((X[:, :, cols.index("a_osap")] > 0) & dispo).sum(1) / nd_)
        reg_cols.append("regime_osap")
    for nom_, r_ in [("regime_tnic", 1), ("regime_brevets", 2)]:
        reg.append(((voisins[:, :, r_, 0] >= 0) & dispo).sum(1) / nd_)
        reg_cols.append(nom_)
    ctx = np.concatenate([ctx, np.stack(reg, 1).astype(np.float32)], 1)
    ctx_cols += reg_cols

    # ---- nœuds non-entreprise (09 §3.1) : secteurs, facteurs, thèmes, fonds (ig/donnees/noeuds_annexes.py)
    anx = na_.annexes(secteur49, X, cols, dates_dec, dispo, ti)
    noms_annexes = {"facteur": anx.pop("noms_facteur"), "theme": anx.pop("noms_theme")}
    anx_b, noms_b = na_.banques(cik_ent, dates_dec, dispo)                        # DEC-82, étape 6 (Y-9C)
    anx.update(anx_b)
    anx_r, noms_r = na_.regions(brutes, dates_dec, dispo)                          # DEC-90 : nœuds région
    anx.update(anx_r)
    noms_annexes["region"] = noms_r
    if anx_etat:
        anx.update(anx_etat)
        noms_annexes["etat"] = list(na_.ETATS)
        if verbose:
            print("   nœuds État : entreprises-mois reliées : %d" % int((anx_etat["W_etat"].sum(2) > 0).sum()), flush=True)
    if noms_b:
        noms_annexes["banque"] = noms_b
        if verbose:
            print("   nœuds banque : %d ; entreprises-mois reliées : %d ; mois avec Y-9C connu : %d"
                  % (len(noms_b), int((anx_b["W_banque"].sum(2) > 0).sum()),
                     int((anx_b["Z_banque"][:, :, -1].max(1) > 0).sum())), flush=True)

    # ---- frais : spread selon la taille (rang de capitalisation dans l'univers)
    c_ = cfg["couts"]
    spread = np.zeros((M, N), np.float32)
    for a in range(M):
        rk = _rang(np.log(np.where(dispo[a], cap_classe[a], np.nan)), dispo[a]) + 0.5
        spread[a] = (c_["spread_max_pb"] - (c_["spread_max_pb"] - c_["spread_min_pb"]) * rk) / 1e4

    os.makedirs(chemin("donnees", "derive"), exist_ok=True)
    np.savez_compressed(chemin("donnees", "derive", "panneau.npz"),
                        X=X, dispo=dispo, w_idx=w_idx.astype(np.float32), cap=cap_classe.astype(np.float32),
                        ret=ret.astype(np.float32), bench=bench, cash=cash, ctx=ctx, secteur=groupes,
                        voisins=voisins, poids_v=poids_v, poids_v_brut=poids_v_brut, spread=spread, n_membres=n_membres,
                        sans_cours=sans_cours, sans_cap=sans_cap.sum(1), cap_firme=cap_firme.astype(np.float32),
                        flottant=flottant, attr_v=attr_v.astype(np.float16),
                        **{k_: v_.astype(np.float16) if k_.startswith("W_") else v_ for k_, v_ in anx.items()})
    meta = {"mois": [str(m) for m in mois], "tickers": tick, "colonnes": cols, "ctx": ctx_cols,
            "symbole_du_mois": {str(mois[a_]): {str(i_): x_ for (aa_, i_), x_ in sym_de.items() if aa_ == a_ and x_ != tick[i_]}
                                for a_ in range(M)},
            "rejet_couverture": rejet_couverture, "partiels": partiels, "source_cap": source_cap, "hors_bornes": hors_bornes, "annexes": ["secteur", "facteur", "theme", "fonds"] + (["banque"] if noms_b else []) + ["region"] + (["etat"] if anx_etat else []), "noms_annexes": noms_annexes,
            "attributs_aretes": ["anciennete", "variation_rang_12m", "age_information", "part_revenus_fournisseur",
                                                 "part_couts_client"], "colonnes_retirees": retirees, "secteurs_fusionnes_ff12": secteurs_fusionnes,
            "tiingo": controle_t["statut"].value_counts().to_dict(), "secteur_repli_sic_actuel": int(repli_sic),
            "groupes": ["secteur_ff49", "ville_siege", "metro_siege"], "relations": list(RELATIONS_ORDRE),
            "evenements": {"seuil": seuil_ev, "demi_vie_mois": 1.0},
            "inities": {"validite_mois": float(ins.get("validite_mois", 18)), "max_entreprises": max_ent,
                        "personnes_ecartees": personnes_ecartees},
            "actionnaires_communs": {"k": k_act, "avec_indiciels": bool(ac.get("avec_indiciels", False))},
            "liens_nommes": {"k": k_nom},
            "couverture_aretes": couverture_aretes, "osap": osap_cols, "couverture_attributs_ajoutes": couverture_plus,
            "villes": {str(v): k for k, v in codes_v.items()},
            "mois_cap_par_flottant": echelle,
            "fin_autorisee": None if fa is None else str(fa),
            "dates_decision": [str(jours[i].date()) for i in d_idx]}
    with open(chemin("donnees", "derive", "panneau_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


class Panneau:
    """Lecture du panneau (np.load) avec accès par nom."""

    # variantes sans une source qui s'arrête avant la période de test (audit D2) : colonnes neutralisées (rang médian,
    # drapeau « absent ») et arêtes retirées, pour mesurer ce que la source apporte
    SOURCES_RETIRABLES = {
        "tnic": {"colonnes": ["voisins_r1_tnic", "voisins_r12_tnic"], "relations": ["tnic"]},
        "vtnic": {"colonnes": [], "relations": ["amont_vtnic", "aval_vtnic"]},
        "y9c": {"colonnes": [], "relations": [], "annexes": ["banque"]},      # Y-9C + Call Reports (DEC-83, DEC-84)
        "ritter": {"colonnes": ["mois_depuis_ipo", "age_entreprise", "ipo_capital_risque", "ipo_double_classe"],
                   "relations": []},
        "fluidite": {"colonnes": ["fluidite_produits"], "relations": []},
        "gpr": {"colonnes": [], "relations": [], "ctx_prefixe": "gpr"},
        "cli": {"colonnes": [], "relations": [], "ctx_prefixe": "cli_"},
        "metro": {"colonnes": [], "relations": [], "groupes": ["metro_siege"]},
        "evenements": {"colonnes": [], "relations": ["evenements"]},                  # DEC-85
        "fnspid": {"colonnes": ["articles_1m", "attention_anormale", "voisins_r1_co_mentions"], "relations": ["co_mentions"],
                   "ctx_prefixe": "regime_fnspid"},                                  # DEC-87
        # DEC-86 / DEC-88 : facteurs FRED ajoutés et thèmes JKP (colonnes de bêta ET liens vers leurs nœuds)
        "facteurs_plus": {"colonnes": [], "relations": [], "noeuds": ("facteur", [
            "gaz", "cuivre", "euro", "yen", "yuan", "taux_3m", "taux_2a", "inflation", "inflation_sj", "emploi",
            "chomage", "production", "ventes_detail", "logement", "salaires", "confiance", "conditions_fin", "m2",
            "courbure"])},
        "vol_cboe": {"colonnes": [], "relations": [], "noeuds": ("facteur", ["vol_skew", "vol_vvix", "vol_pente"])},
        "positions_cftc": {"colonnes": [], "relations": [], "noeuds": ("facteur", [
            "cftc_sp500", "cftc_ust10", "cftc_wti", "cftc_or", "cftc_usd"])},        # Cboe et CFTC, 08/12/2026
        "aqr": {"colonnes": [], "relations": [], "noeuds_prefixe": ("theme", "theme_aqr_")},   # DEC-91
        "jkp": {"colonnes": [], "relations": [], "noeuds_prefixe": ("theme", "theme_jkp_")},
        "cape": {"colonnes": [], "relations": [], "ctx_prefixe": "cape"},              # DEC-89
        "regions": {"colonnes": [], "relations": [], "annexes": ["region"]},            # DEC-90
        "etat": {"colonnes": ["contrats_federaux_ca"], "relations": [], "annexes": ["etat"]},   # DEC-97
        "effectifs": {"colonnes": ["effectifs_par_mdollar"], "relations": []},                  # DEC-97
        "ppi": {"colonnes": ["ppi_croissance_12m", "ppi_pression_prix"], "relations": []},     # BLS PPI, 08/12
        "ftd": {"colonnes": ["ftd_valeur_cap", "ftd_anormal"], "relations": []},             # SEC FTD, 08/12
        "splc_poids": {"colonnes": [], "relations": [], "attr_canaux": [3, 4]},          # poids SPLC des arêtes
        # arêtes du modèle de base, retirables pour l'ablation (audit de l'architecte du 09/12/2026, I4)
        "actionnaires": {"colonnes": ["voisins_r1_actionnaires_communs"], "relations": ["actionnaires_communs"]},
        "correlation": {"colonnes": ["voisins_r1_correlation"], "relations": ["correlation"]},
        "liens_nommes": {"colonnes": ["voisins_r1_clients", "voisins_r1_fournisseurs", "voisins_r12_clients",
                                     "voisins_r12_fournisseurs", "a_voisins_clients", "a_voisins_fournisseurs"],
                         "relations": ["clients", "fournisseurs", "contrats"]},
        "retour_saison": {"colonnes": COLS_RETOUR_SAISON, "relations": []},       # recherche du 09/12/2026
        "voisins_rendements": {"colonnes": COLS_VOISINS + ["a_voisins_clients", "a_voisins_fournisseurs",
                                                           "a_voisins_brevets"], "relations": []},  # plan du 09/12/2026
        "valeur_relative_tnic": {"colonnes": ["bm_tnic", "ep_tnic", "sp_tnic", "marge_op_tnic", "croissance_ca_tnic"],
                                 "relations": []},                                     # en_main.VALEUR_RELATIVE, 08/12
        "qcew": {"colonnes": ["qcew_croissance_salaire", "qcew_croissance_emploi", "qcew_pression_salariale"],
                 "relations": []},                                                          # BLS QCEW (08/12/2026)
        "somme_parties": {"colonnes": ["decote_somme_parties"], "relations": []},               # DEC-97
        "regles": {"colonnes": ["regles_secteur_12m", "regles_significatives_secteur_12m"], "relations": []},  # DEC-97
        "texte_10k": {"colonnes": ["avantage_marque", "avantage_brevets", "avantage_reseau", "avantage_cout",
                                   "avantage_reglementaire", "client_etat"], "relations": []},   # DEC-95
        "inities": {"colonnes": ["achats_inities_6m", "ventes_inities_6m", "acheteurs_inities_6m"],
                    "relations": ["dirigeants_communs"]},
        "kpss": {"colonnes": ["brevets_12m", "valeur_brevets_capitalisation", "a_brevets", "voisins_r1_brevets",
                           "a_voisins_brevets"], "relations": ["brevets"]},
        "osap": {"prefixe": "osap_", "colonnes": ["a_osap"], "relations": []},
        # EDGAR-CORPUS s'arrête en 2020 : absent de toute la validation et du test (audit v5 P4)
        "lazy_prices": {"prefixe": "similarite_10k", "colonnes": ["variation_longueur_10k"], "relations": []},
    }

    # tableaux d'affichage et de contrôle que le scoreur, le réseau et le PPO ne lisent jamais (audit de l'architecte du
    # 09/12/2026, B1 : 4 processus × panneau complet ≈ 15 Go sur 8) ; leger=True ne les charge pas du tout
    LEGERS_INUTILES = ("poids_v_brut", "cap_firme", "flottant", "sans_cours", "sans_cap", "n_membres")

    def __init__(self, path=None, sans=None, leger=False):
        path = path or chemin("donnees", "derive", "panneau.npz")
        z = np.load(path)
        self.__dict__.update({k: z[k] for k in z.files if not (leger and k in self.LEGERS_INUTILES)})
        with open(path.replace("panneau.npz", "panneau_meta.json")) as f:
            self.meta = json.load(f)
        self.mois = pd.PeriodIndex(self.meta["mois"], freq="M")
        self.colonnes = self.meta["colonnes"]
        self.M, self.N, self.F = self.X.shape
        if sans is None:                    # par défaut : les sources exclues de config.yaml (entraînement)
            from ig import charger_config
            sans = charger_config().get("entrainement_variantes", {}).get("sources_exclues") or []
        self.sources_exclues = list(sans)
        for src in sans:
            r = self.SOURCES_RETIRABLES[src]
            # colonne inconnue (ni dans le panneau, ni retirée comme doublon / vide) : erreur, plus d'oubli silencieux
            # (audit de l'architecte du 09/12/2026, I3)
            inconnues = [c for c in r["colonnes"] if c not in self.colonnes
                         and c not in self.meta.get("colonnes_retirees", {})]
            if inconnues:
                raise ValueError("source %s : colonnes inconnues du panneau %s" % (src, inconnues))
            rel_inc = [n for n in r.get("relations", []) if n not in self.meta.get("relations", [])]
            if rel_inc:
                raise ValueError("source %s : relations inconnues du panneau %s" % (src, rel_inc))
            for k, c in enumerate(self.colonnes):
                if c in r["colonnes"] or (r.get("prefixe") and c.startswith(r["prefixe"])):
                    self.X[:, :, k] = np.where(self.dispo, -0.5 if c.startswith("a_") else 0.0, 0.0)
            for nom in r["relations"]:
                if nom in self.meta.get("relations", []):
                    q = self.meta["relations"].index(nom)
                    self.voisins[:, :, q, :] = -1
                    self.poids_v[:, :, q, :] = 0.0
            for c_ in r.get("attr_canaux", []):               # attributs d'arête (poids SPLC) : mis à 0
                if hasattr(self, "attr_v") and self.attr_v.shape[-1] > c_:
                    self.attr_v[..., c_] = 0
            if r.get("ctx_prefixe"):                         # variables de contexte : mises à 0 (DEC-84)
                for k, c in enumerate(self.meta.get("ctx", [])):
                    if c.startswith(r["ctx_prefixe"]):
                        self.ctx[:, k] = 0.0
            for g_ in r.get("groupes", []):                  # groupes : aucun membre (−1)
                if g_ in self.meta.get("groupes", []) and self.secteur.ndim == 3:
                    self.secteur[:, :, self.meta["groupes"].index(g_)] = -1
            noeuds_ = []                                       # nœuds annexes nommés : colonne expo_ + liens
            if r.get("noeuds"):
                noeuds_ = [(r["noeuds"][0], n_) for n_ in r["noeuds"][1]]
            if r.get("noeuds_prefixe"):
                t_, pf_ = r["noeuds_prefixe"]
                noeuds_ = [(t_, n_) for n_ in self.meta.get("noms_annexes", {}).get(t_, []) if n_.startswith(pf_)]
            for t_, n_ in noeuds_:
                if "expo_" + n_ in self.colonnes:
                    k = self.colonnes.index("expo_" + n_)
                    self.X[:, :, k] = 0.0
                noms_ = self.meta.get("noms_annexes", {}).get(t_, [])
                if n_ in noms_ and hasattr(self, "W_" + t_):
                    W_ = getattr(self, "W_" + t_)
                    W_[:, :, noms_.index(n_)] = 0
            for t_ in r.get("annexes", []):                 # nœuds annexes : liens mis à 0 (DEC-82)
                if hasattr(self, "W_" + t_):
                    setattr(self, "W_" + t_, np.zeros_like(getattr(self, "W_" + t_)))

    def indice_mois(self, m):
        return int(self.mois.get_loc(pd.Period(m, "M")))
