"""Nœuds NON-entreprise du plan (09 §3.1) et attributs de temps des arêtes (09 §4), à partir des données en main.

Nœuds annexes (un état par mois, des liens pondérés vers les entreprises ; le réseau leur envoie et en reçoit des
messages par type, ig/reseau.py) :
  secteur  49 secteurs Fama-French : rendements 1, 3, 12 mois (French) ; lien = appartenance (FF49 daté)
  facteur  taux 10 ans, pente, crédit, pétrole, VIX, dollar : variations 1, 3, 12 mois ; lien = bêta de l'entreprise
           (rang du mois de expo_*, signé)
  theme    8 thèmes OSAP : rendements 1, 3, 12 mois ; lien = bêta au thème (rang de expo_theme_*)
  fonds    100 plus gros gérants 13F du trimestre visible (portefeuille + 45 jours) : rang de taille, rotation, flux ;
           lien = part de la valeur 13F de l'entreprise détenue par ce gérant
Attributs de temps de chaque arête [M, N, R, k, 3] : ancienneté (mois consécutifs, / 36, ≤ 1), variation du rang de
force sur 12 mois, âge de l'information (mois depuis le dépôt source, / 15, ≤ 1 ; 0 pour les liens recalculés chaque mois).
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from ig import chemin
from ig.donnees import plus

FACTEURS = ["taux_10a", "pente", "credit", "petrole", "vix", "dollar", "courbure"] + list(plus.FACTEURS_MARCHE) + \
    list(plus.FACTEURS_MACRO) + plus.FACTEURS_VOL + plus.FACTEURS_CFTC          # 33 facteurs (7 de base + marché + macro + Cboe + CFTC ; 25 avant le 08/12/2026)


def _cumul(r, n):
    """Somme glissante sur n mois (le mois courant compris) d'un tableau [M, K]."""
    out = np.full_like(r, np.nan, dtype=float)
    c = np.nancumsum(np.nan_to_num(r), 0)
    for a in range(len(r)):
        out[a] = c[a] - (c[a - n] if a >= n else 0)
    return out


def _etat_rendements(r):
    """[M, K] rendements mensuels → [M, K, 3] (1, 3, 12 mois), manquant = 0."""
    return np.nan_to_num(np.stack([r, _cumul(r, 3), _cumul(r, 12)], -1)).astype(np.float32)


def annexes(secteur49, X, cols, dates_dec, dispo, ti):
    M, N = dispo.shape
    out = {}
    # secteurs
    rs = plus.rendements_secteurs(dates_dec)                          # [M, 49]
    out["Z_secteur"] = _etat_rendements(rs)
    W = np.zeros((M, N, 49), np.float32)
    a_, i_ = np.where((secteur49 >= 0) & (secteur49 < 49) & dispo)
    W[a_, i_, secteur49[a_, i_]] = 1.0
    out["W_secteur"] = W
    # facteurs
    var = plus.facteurs_mensuels(dates_dec)
    fac = [f for f in FACTEURS if f in var and ("expo_" + f) in cols]
    # DEC-86 : variations mises à l'échelle par leur écart-type sur les mois ≤ entrainement_fin (unités très
    # différentes : log-prix, points de taux, indices) ; aucune donnée de validation ni de test dans l'échelle
    if fac:
        from ig import charger_config
        fin_e = pd.Period(charger_config()["periodes"]["entrainement_fin"], "M")
        en_e = np.array([pd.Timestamp(d).to_period("M") <= fin_e for d in dates_dec])
        F = np.stack([np.asarray(var[f], float) for f in fac], 1)
        F = F / np.maximum(np.nanstd(F[en_e], 0), 1e-12)
        out["Z_facteur"] = _etat_rendements(F)
    else:
        out["Z_facteur"] = np.zeros((M, 1, 3), np.float32)
    out["W_facteur"] = np.stack([np.where(dispo, X[:, :, cols.index("expo_" + f)], 0) for f in fac], -1).astype(
        np.float32) if fac else np.zeros((M, N, 1), np.float32)
    out["noms_facteur"] = fac
    # thèmes
    th = plus.rendements_themes(dates_dec)
    ths = [t for t in th if ("expo_" + t) in cols]
    out["Z_theme"] = _etat_rendements(np.stack([np.asarray(th[t], float) for t in ths], 1)) if ths else \
        np.zeros((M, 1, 3), np.float32)
    out["W_theme"] = np.stack([np.where(dispo, X[:, :, cols.index("expo_" + t)], 0) for t in ths], -1).astype(
        np.float32) if ths else np.zeros((M, N, 1), np.float32)
    out["noms_theme"] = ths
    # fonds
    Zf = np.zeros((M, 100, 3), np.float32)
    Wf = np.zeros((M, N, 100), np.float32)
    ft = chemin("donnees", "derive", "fonds_top.parquet")
    fp = chemin("donnees", "derive", "fonds_top_positions.parquet")
    if os.path.exists(ft) and os.path.exists(fp):
        top = pd.read_parquet(ft)
        pos = pd.read_parquet(fp)
        top["visible"] = pd.to_datetime(top["rdate"]) + pd.Timedelta(days=45)
        rds = np.array(sorted(top["rdate"].unique()), dtype="datetime64[ns]")
        vis = rds + np.timedelta64(45, "D")
        par_t = {pd.Timestamp(r): g for r, g in top.groupby("rdate")}
        par_p = {pd.Timestamp(r): g for r, g in pos.groupby("rdate")}
        dd = pd.DatetimeIndex(dates_dec).values
        for a in range(M):
            q = int(np.searchsorted(vis, dd[a], side="right") - 1)
            if q < 0 or (dd[a] - rds[q]) > np.timedelta64(200, "D"):
                continue
            r = pd.Timestamp(rds[q])
            g = par_t[r]
            k = g["rang"].values
            Zf[a, k, 0] = 0.5 - k / 99.0                             # rang de taille (le plus gros = 0,5)
            Zf[a, k, 1] = g["rotation"].values
            Zf[a, k, 2] = np.clip(g["flux"].values, -1, 1)
            p_ = par_p.get(r)
            if p_ is None:
                continue
            ii = p_["ticker"].map(ti)
            ok = ii.notna().values
            ii = ii[ok].astype(int).values
            Wf[a, ii, p_["rang"].values[ok]] = p_["part"].values[ok]
            Wf[a, ~dispo[a]] = 0
    out["Z_fonds"], out["W_fonds"] = Zf, Wf
    return out


def attributs_aretes(voisins, poids_v, age_v, extra=None):
    """voisins, poids_v (rangs), age_v (mois, NaN = sans objet) [M, N, R, k] → [M, N, R, k, 3 (+2)].
    extra : {indice de relation : [M, N, k, 2]} attributs supplémentaires (poids SPLC des clients / fournisseurs :
    part des revenus du fournisseur, part des coûts du client ; 08/12/2026), 0 pour les autres relations.
    float16 : 5 attributs tiennent dans moins de mémoire que 3 en float32 (8 Go de RAM)."""
    M, N, R, K = voisins.shape
    att = np.zeros((M, N, R, K, 3 + (2 if extra else 0)), np.float16)
    for r_, x_ in (extra or {}).items():
        att[:, :, r_, :x_.shape[2], 3:5] = x_[:, :, :K]
    prec = [dict() for _ in range(R)]                     # (i, j) → (ancienneté, rang) du mois précédent
    histo = []                                           # par mois : liste de R dict (i, j) → rang
    for a in range(M):
        cour = [dict() for _ in range(R)]
        for r in range(R):
            ii, qq = np.where(voisins[a, :, r, :] >= 0)
            for i, q in zip(ii, qq):
                j = int(voisins[a, i, r, q])
                rg = float(poids_v[a, i, r, q])
                anc = prec[r].get((i, j), (0, 0))[0] + 1
                cour[r][(i, j)] = (anc, rg)
                rg12 = histo[a - 12][r].get((i, j)) if a >= 12 else None
                att[a, i, r, q, 0] = min(anc / 36.0, 1.0)
                att[a, i, r, q, 1] = rg - (rg12 if rg12 is not None else 0.0)
                ag = age_v[a, i, r, q]
                att[a, i, r, q, 2] = min(ag / 15.0, 1.0) if np.isfinite(ag) else 0.0
        prec = cour
        histo.append([{k: v[1] for k, v in cr.items()} for cr in cour])
        if a >= 13:
            histo[a - 13] = None
    return att


ETAT_BANQUE = ["taille", "depots_actifs", "tier1", "pertes_latentes_fp", "croissance_prets_12m", "part_non_assures",
               "y9c_connu", "call_connu"]


def _dernier_visible(g, dd, validite_jours):
    """g trié par fin_trimestre (colonnes fin_trimestre, visible) → indice de la dernière ligne visible à chaque date de
    décision, −1 si aucune ou plus vieille que `validite_jours` jours."""
    if g.empty:
        return np.full(len(dd), -1)
    vis = g["visible"].values.astype("datetime64[ns]")
    q = np.searchsorted(vis, dd.values, side="right") - 1
    fin = g["fin_trimestre"].values.astype("datetime64[ns]")
    trop_vieux = (dd.values - fin[np.maximum(q, 0)]) > np.timedelta64(validite_jours, "D")
    return np.where((q >= 0) & ~trop_vieux, q, -1)


def banques(cik_ent, dates_dec, dispo, validite_jours=200):
    """Nœuds banque (DEC-82 étape 6, DEC-84) : une banque prêteuse = une holding du FR Y-9C (donnees/derive/rssd_cik.csv).
    État [M, K, 8] du dernier trimestre VISIBLE (fin de trimestre + 60 jours), au plus `validite_jours` jours :
    taille (log10 actifs, centré), dépôts / actifs, ratio Tier 1, pertes latentes sur titres / fonds propres,
    croissance des prêts sur 4 trimestres (log), part des dépôts non assurés, drapeaux de source.
    Source : Y-9C de la holding s'il est connu ; sinon Call Report de sa banque principale (banque_principale.parquet :
    comble 2021 T2 → aujourd'hui ; pertes latentes tirées de RC-B, DEC-89).
    La part non assurée vient toujours du Call Report (absente du Y-9C).
    Lien [M, N, K] : 1 si la banque est nommée prêteuse de l'entreprise (Notes SEC « banque », 8-K 1.01 / 2.03)
    dans un dépôt des 15 derniers mois, strictement avant la décision."""
    M, N = dispo.shape
    pr = chemin("donnees", "derive", "rssd_cik.csv")
    py = chemin("donnees", "derive", "y9c_banques.parquet")
    if not (os.path.exists(pr) and os.path.exists(py)):
        return {}, []
    rc = pd.read_csv(pr)
    K = len(rc)
    y = pd.read_parquet(py)
    y = y[y["rssd"].isin(rc["rssd"])].sort_values("fin_trimestre")
    pc, pp = chemin("donnees", "derive", "call_banques.parquet"), chemin("donnees", "derive", "banque_principale.parquet")
    call = None
    if os.path.exists(pc) and os.path.exists(pp):
        bp = pd.read_parquet(pp)
        cb = pd.read_parquet(pc)
        call = bp.merge(cb, left_on=["rssd_banque", "fin_trimestre"], right_on=["rssd", "fin_trimestre"])
        call = call.sort_values("fin_trimestre")
    dd = pd.DatetimeIndex(dates_dec)
    Z = np.zeros((M, K, len(ETAT_BANQUE)), np.float32)
    for k, rssd in enumerate(rc["rssd"]):
        g = y[y["rssd"] == rssd].reset_index(drop=True)
        prets_4t = g["prets"].shift(4)
        qy = _dernier_visible(g, dd, validite_jours)
        c = call[call["rssd_holding"] == rssd].reset_index(drop=True) if call is not None else pd.DataFrame()
        qc = _dernier_visible(c, dd, validite_jours)
        prets_c4 = c["prets"].shift(4) if len(c) else None
        for a in range(M):
            with np.errstate(all="ignore"):
                if qc[a] >= 0:
                    rcl = c.iloc[qc[a]]
                    na = rcl["non_assures"] / rcl["depots"]
                    Z[a, k, 5] = na if np.isfinite(na) else 0.0
                if qy[a] >= 0:
                    r = g.iloc[qy[a]]
                    Z[a, k, :5] = [(np.log10(r["actifs"]) - 11.0) / 1.5,
                                   r["depots"] / r["actifs"],
                                   r["tier1"] if np.isfinite(r["tier1"]) else 0.0,
                                   np.clip(r["pertes_latentes"] / r["fonds_propres"], -1, 1),
                                   np.clip(np.log(r["prets"] / prets_4t.iat[qy[a]]), -1, 1)]
                    Z[a, k, 6] = 1.0
                elif qc[a] >= 0:
                    pl_ = rcl.get("pertes_latentes", np.nan) / rcl["fonds_propres"]
                    Z[a, k, :5] = [(np.log10(rcl["actifs"]) - 11.0) / 1.5,
                                   rcl["depots"] / rcl["actifs"],
                                   rcl["tier1"] if np.isfinite(rcl["tier1"]) else 0.0,
                                   np.clip(pl_, -1, 1) if np.isfinite(pl_) else 0.0,      # DEC-89 (RC-B)
                                   np.clip(np.log(rcl["prets"] / prets_c4.iat[qc[a]]), -1, 1)]
                    Z[a, k, 7] = 1.0
    Z = np.nan_to_num(Z)
    # liens entreprise → banque prêteuse
    ln = pd.read_parquet(chemin("donnees", "derive", "liens_nommes.parquet"))
    ln = ln[ln["type"] == "banque"][["cik", "cik_cible", "accepted"]]
    c8 = pd.read_parquet(chemin("donnees", "derive", "contreparties_8k.parquet"))
    pret = c8["preteur"].fillna(False).astype(bool) if "preteur" in c8 else c8["banque"] == True  # noqa : E712
    c8 = c8[(c8["banque"] == True) & pret][["cik", "cik_cible", "acceptation"]].rename(  # noqa : E712
        columns={"acceptation": "accepted"})
    L = pd.concat([ln, c8], ignore_index=True).dropna()
    L["accepted"] = pd.to_datetime(L["accepted"], errors="coerce", utc=True).dt.tz_localize(None)
    kb = {int(c): k for k, c in enumerate(rc["cik"])}
    L = L[L["cik_cible"].astype(int).isin(kb)].dropna(subset=["accepted"])
    W = np.zeros((M, N, K), np.float32)
    t = L["accepted"].values.astype("datetime64[ns]")
    for a in range(M):
        ok = (t < dd.values[a]) & (t >= (dd[a] - pd.DateOffset(months=15)).to_datetime64())
        for c, cb in zip(L["cik"].values[ok], L["cik_cible"].values[ok]):
            for i in cik_ent.get(int(c), []):
                if dispo[a, i]:
                    W[a, i, kb[int(cb)]] = 1.0
    return {"Z_banque": Z, "W_banque": W}, list(rc["nom_y9c"])


REGIONS = ["usa", "europe", "asie", "ameriques_hors_usa"]
ETAT_REGION = ["marche_1m", "marche_3m", "marche_12m", "gpr", "connu",
               # WEO du FMI (millésime publié avant la décision ; pays pondérés par le PIB en dollars du millésime)
               "weo_croissance_a", "weo_croissance_a1", "weo_revision_a1", "weo_inflation_a", "weo_connu"]


def regions(parts, dates_dec, dispo):
    """Nœuds région (DEC-90, 09 §3.1, §6 canal devises et géographie) : États-Unis, Europe (EMEA), Asie-Pacifique,
    Amériques hors États-Unis. État [M, 4, 5] : rendement du marché régional en dollars sur 1, 3, 12 mois (JKP, pays
    pondérés par la capitalisation ; mois écoulé, connu à la décision ; jusqu'en 2024-12), risque géopolitique moyen
    des pays de la région (GPR, mois m − 1, / moyenne de la région avant 2021), drapeau « marché connu ». Lien [M, N, 4] = part du chiffre
    d'affaires dans la région (Notes SEC ; États-Unis = 1 − part hors États-Unis) ; 0 si la part n'est pas publiée.
    `parts` : valeurs BRUTES {part_ca_europe, part_ca_asie, part_ca_ameriques_hors_usa, part_ca_hors_usa} [M, N]."""
    M, N = dispo.shape
    dd = pd.DatetimeIndex(dates_dec)
    per = dd.to_period("M")
    Z = np.zeros((M, len(REGIONS), len(ETAT_REGION)), np.float32)
    pm = chemin("donnees", "derive", "marches_regions_mensuels.parquet")
    if os.path.exists(pm):
        m = pd.read_parquet(pm)
        m.index = pd.PeriodIndex(m.index, freq="M")
        for k, reg in enumerate(REGIONS):
            if reg not in m:
                continue
            r = m[reg].reindex(per).values.astype(float)        # mois de la décision : écoulé à la fin du mois
            Z[:, k, 0:3] = _etat_rendements(r[:, None])[:, 0, :]
            Z[:, k, 4] = np.isfinite(r)
    _weo_regions(Z, dd)
    return _liens_regions(parts, dispo, Z, per, chemin("donnees", "brut", "gpr", "data_gpr_export.dta"))


def _weo_regions(Z, dd):
    """Prévisions du FMI par région (scripts/extraire_weo.py) : pour chaque décision, le dernier millésime VISIBLE
    (publié au moins le mois précédent) ; croissance réelle prévue pour l'année civile de la décision (a) et la
    suivante (a + 1), révision de la prévision a + 1 depuis le millésime précédent (même année cible), inflation
    prévue (a), en points de pourcentage / 100 ; pays pondérés par le PIB en dollars de l'année a du millésime."""
    f = chemin("donnees", "derive", "weo_millesimes.parquet")
    if not os.path.exists(f):
        return
    from ig.donnees.regions_pays import PAYS
    w = pd.read_parquet(f)
    mil = w[["millesime", "visible"]].drop_duplicates().sort_values("visible")
    vis = mil["visible"].values.astype("datetime64[ns]")
    piv = {m_: g.pivot_table(index=["iso", "annee"], columns="indicateur", values="valeur", aggfunc="first")
           for m_, g in w.groupby("millesime")}

    ordre = list(mil["millesime"])

    def poids(m_, an):
        """PIB en dollars des pays pour l'année an, dans le millésime m_ ou, s'il ne le publie pas (avril 2020 :
        WEO abrégé), dans le dernier millésime antérieur qui le publie (déjà connu à la décision)."""
        for q_ in range(ordre.index(m_), -1, -1):
            t = piv[ordre[q_]]
            if "pib_usd" in t:
                try:
                    x = t.xs(an, level="annee")["pib_usd"].dropna()
                except KeyError:
                    continue
                if len(x):
                    return x
        return pd.Series(dtype=float)

    def moy(m_, pays, an, ind):
        tab = piv[m_]
        try:
            x = tab.xs(an, level="annee")
        except KeyError:
            return np.nan
        if ind not in x:
            return np.nan
        v = x.loc[x.index.isin(pays), ind].dropna()
        # hyperinflation / effondrement d'un pays (Venezuela 2018 : 21 020 % d'inflation, région « Amériques hors USA »
        # à 210 en fraction ; section C lot 5, 09/12/2026) : chaque pays plafonné avant la moyenne pondérée par le PIB
        v = v.clip(-10, 50) if ind == "inflation" else v.clip(-30, 30)
        w_ = poids(m_, an).reindex(v.index)
        ok = w_.notna() & (w_ > 0)
        return float(np.average(v[ok], weights=w_[ok])) if ok.any() else np.nan
    cache = {}
    for a, d in enumerate(dd.values):
        q = int(np.searchsorted(vis, d, side="right") - 1)
        if q < 0:
            continue
        m_, an = mil["millesime"].iloc[q], pd.Timestamp(d).year
        for k, reg in enumerate(REGIONS):
            cle = (m_, reg, an)
            if cle not in cache:
                c0, c1 = moy(m_, PAYS[reg], an, "croissance_pib"), moy(m_, PAYS[reg], an + 1, "croissance_pib")
                inf = moy(m_, PAYS[reg], an, "inflation")
                rev = np.nan
                if q > 0:
                    rev = c1 - moy(mil["millesime"].iloc[q - 1], PAYS[reg], an + 1, "croissance_pib")
                cache[cle] = (c0, c1, rev, inf)
            c0, c1, rev, inf = cache[cle]
            Z[a, k, 5:10] = [np.nan_to_num(c0) / 100, np.nan_to_num(c1) / 100, np.nan_to_num(rev) / 100,
                             np.nan_to_num(inf) / 100, float(np.isfinite(c0))]


def _liens_regions(parts, dispo, Z, per, pg):
    M, N = dispo.shape
    if os.path.exists(pg):
        from ig.donnees.regions_pays import PAYS
        g = pd.read_stata(pg).set_index("month").sort_index()
        g.index = g.index.to_period("M")
        for k, reg in enumerate(REGIONS):
            cols = ["GPRC_" + p for p in PAYS[reg] if "GPRC_" + p in g.columns]
            if cols:                       # GPR par pays : part d'articles ; / moyenne de la région avant 2021
                serie = g[cols].mean(1)
                base = serie[serie.index <= pd.Period("2020-12", "M")].mean()
                Z[:, k, 3] = np.nan_to_num(serie.reindex(per - 1).values / base)
    W = np.zeros((M, N, len(REGIONS)), np.float32)
    hors = np.asarray(parts.get("part_ca_hors_usa", np.full((M, N), np.nan)), float)
    for k, nom in ((1, "part_ca_europe"), (2, "part_ca_asie"), (3, "part_ca_ameriques_hors_usa")):
        v = np.asarray(parts.get(nom, np.full((M, N), np.nan)), float)
        W[:, :, k] = np.where(np.isfinite(v), np.clip(v, 0, 1), 0)
    # États-Unis : 1 − part hors États-Unis si publiée ; sinon 1 − somme des régions publiées ; sans aucune ventilation
    # géographique, 1 (hypothèse : la SEC impose de publier les ventes étrangères significatives ; le drapeau a_ca_geo
    # dit au modèle que la part n'est pas publiée) — DEC-90 bis
    W[:, :, 0] = np.where(np.isfinite(hors), np.clip(1 - hors, 0, 1), np.clip(1 - W[:, :, 1:].sum(-1), 0, 1))
    W[~dispo] = 0
    return {"Z_region": Z, "W_region": W}, list(REGIONS)


ETATS = ["defense", "civil"]
ETAT_ETAT = ["croissance_3m", "croissance_12m", "part_membres", "connu"]


def contrats_federaux(cik_vers_ent):
    """USAspending (scripts/telecharger_usaspending.py) → (trimestre, cik, defense, obligation) : la société mère
    enregistrée À L'ACTION (point-in-time) est rapprochée d'un CIK du panneau par ses noms SEC actuels et anciens
    (ig/donnees/liens_nommes.py), plus quelques alias de holdings fédérales vérifiés à la main."""
    from ig.donnees import liens_nommes as ln
    p = chemin("donnees", "derive", "usaspending_trimestres.parquet")
    if not os.path.exists(p):
        return None
    u = pd.read_parquet(p)
    d = ln.dictionnaire(set(cik_vers_ent))
    sans = {k.replace(" ", ""): v for k, v in d.items()}
    for a, b in ALIAS_FEDERAUX.items():
        kb = ln.cle(b)
        if kb in d:
            d[ln.cle(a)] = d[kb]
    noms = u["parent_nom"].dropna().unique()
    m = {n: ln.rapprocher(n, d, sans) for n in noms}
    # repli : filiale dont le nom commence par celui d'un membre (« HUMANA GOVERNMENT BUSINESS », « GENERAL DYNAMICS
    # LAND SYSTEMS ») ; pas les coentreprises (« RAYTHEON/LOCKHEED MARTIN JAVELIN JV », « COMPUTER SCIENCES RAYTHEON »)
    cles = sorted((k for k in d if len(k) >= 6), key=len, reverse=True)
    coent = re.compile(r"/|\bJV\b|JOINT|ALLIANCE|PARTNERSHIP|\bTEAM\b")
    for n in noms:
        if m[n] is not None or coent.search(n.upper()):
            continue
        k = ln.cle(n)
        p_ = next((x for x in cles if k.startswith(x + " ")), None)
        if p_ and not any((" " + x + " ") in (" " + k[len(p_):] + " ") for x in cles if d[x] != d[p_]):
            m[n] = d[p_]
    u["cik"] = u["parent_nom"].map(m)
    # alias DATÉS : USAspending réétiquette les anciennes actions avec le nom ACTUEL de la société mère (« RTX
    # CORPORATION » dès 2007) ; avant la fusion Raytheon-UTC (2020-04-03), ces contrats sont ceux de Raytheon Company,
    # pas d'UTC (section C lot 5, 09/12/2026 : UTC 2010-12 à 14,8 % de son CA au lieu de ~0)
    for nom_, (avant_, ancien_) in ALIAS_AVANT.items():
        k_ = ln.cle(ancien_)
        sel = (u["parent_nom"] == nom_) & (u["trimestre"] < avant_)
        u.loc[sel, "cik"] = d.get(k_, np.nan) if k_ in d else np.nan
    return u


# (nom USAspending : (premier trimestre où l'alias général s'applique, société mère AVANT cette date))
ALIAS_AVANT = {"RTX CORPORATION": ("2020_T2", "RAYTHEON CO")}


# holdings enregistrées sous un autre nom que leur nom SEC (contrôlé sur les plus gros montants non rapprochés)
ALIAS_FEDERAUX = {"TITAN II INC": "NORTHROP GRUMMAN CORP",
                  "RTX CORPORATION": "RAYTHEON TECHNOLOGIES CORP",        # ex-UTC (CIK 101829), renommée en 2023
                  "HP, INC.": "HEWLETT PACKARD CO",                       # CIK 47217, renommée en 2015
                  "ACCENTURE PUBLIC LIMITED COMPANY": "ACCENTURE",
                  "ELECTRIC BOAT CORPORATION": "GENERAL DYNAMICS CORP",   # filiale à 100 %
                  "NORTHROP GRUMMAN INNOVATION SYSTEMS LLC": "NORTHROP GRUMMAN CORP",
                  "ROCKWELL COLLINS AUSTRALIA PTY LIMITED": "ROCKWELL COLLINS INC",
                  "OPTUM LABS TOPAZ INC": "UNITEDHEALTH GROUP INC"}
# non rapprochés à dessein : coentreprises (BELL BOEING JOINT PROJECT OFFICE, UNITED LAUNCH ALLIANCE), SAIC (nom porté
# par Leidos avant 2013 puis par la scission, ambigu), sociétés jamais membres (Booz Allen, Fluor, KBR, CACI…)


def etat(cik_ent, dates_dec, dispo, rev, retard_mois=3):
    """Nœuds État (plan/09 §3.1, §6 canal État ; BASES_MANQUANTES §3.3) : Défense et autres agences fédérales.
    Montants des contrats fédéraux (USAspending, transactions des attributions ≥ 1 M$), par trimestre civil, visibles
    `retard_mois` mois après la fin du trimestre (publication différée des contrats de la Défense : 90 jours).
    État [M, 2, 4] : croissance des obligations totales (tous bénéficiaires) sur le dernier trimestre visible contre le
    même trimestre un an plus tôt (log), sur 12 mois contre les 12 mois précédents (log), part des membres de l'indice,
    drapeau. Lien [M, N, 2] = obligations des 12 derniers mois visibles / chiffre d'affaires annuel (≤ 1).
    Renvoie aussi la colonne `contrats_federaux_ca` (somme des deux liens)."""
    M, N = dispo.shape
    u = contrats_federaux(cik_ent)
    if u is None:
        return {}, None
    tri = sorted(u["trimestre"].unique())
    fin_t = {t: pd.Period(t.replace("_T", "Q"), "Q").end_time.normalize() for t in tri}
    vis = {t: fin_t[t] + pd.DateOffset(months=retard_mois) for t in tri}
    tot = u.groupby(["trimestre", "defense"])["obligation"].sum().unstack().reindex(tri).fillna(0.0)
    mem = u.dropna(subset=["cik"]).groupby(["trimestre", "defense"])["obligation"].sum().unstack().reindex(tri)
    mem = mem.fillna(0.0)
    par = u.dropna(subset=["cik"]).groupby(["trimestre", "cik", "defense"])["obligation"].sum()
    par = par.unstack().reindex(columns=[True, False]).fillna(0.0)
    par_t = {t: g.droplevel(0) for t, g in par.groupby(level=0)}
    dd = pd.DatetimeIndex(dates_dec)
    Z = np.zeros((M, 2, len(ETAT_ETAT)), np.float32)
    W = np.zeros((M, N, 2), np.float32)
    for a in range(M):
        v = [t for t in tri if vis[t] <= dd[a]]
        if len(v) < 8 or (dd[a] - fin_t[v[-1]]).days > 200:
            continue
        # 8 trimestres CONTIGUS exigés (relecture du 30/11 : un trimestre absent de la table décalait la fenêtre
        # « 12 mois » sans le dire)
        per = [pd.Period(t.replace("_T", "Q"), "Q") for t in v[-8:]]
        if any((per[i + 1] - per[i]).n != 1 for i in range(7)):
            continue
        der, d12, p12 = v[-1], v[-4:], v[-8:-4]
        for k, de in enumerate([True, False]):
            if de not in tot:
                continue
            with np.errstate(all="ignore"):
                x = tot[de]
                g3 = np.log(max(x[der], 1.0) / max(x[v[-5]], 1.0))
                g12 = np.log(max(x[d12].sum(), 1.0) / max(x[p12].sum(), 1.0))
                pm = mem[de][d12].sum() / max(x[d12].sum(), 1.0) if de in mem else 0.0
            Z[a, k] = [np.clip(g3, -1, 1), np.clip(g12, -1, 1), pm, 1.0]
        # somme ALIGNÉE avec 0 pour un trimestre sans contrat (30/11/2026 : `sum()` de séries d'index différents donnait
        # NaN à toute société absente d'un des 4 trimestres → 25 476 poids W_etat NaN → scoreur et PPO NaN dès le 1er pas)
        s12 = pd.concat([par_t[t] for t in d12 if t in par_t]).groupby(level=0).sum() \
            if any(t in par_t for t in d12) else None
        if s12 is None or not len(s12):
            continue
        for c, ligne in s12.iterrows():
            for i in cik_ent.get(int(c), []):
                if dispo[a, i] and np.isfinite(rev[a, i]) and rev[a, i] > 0:
                    W[a, i] = np.clip(np.maximum(ligne.values, 0) / rev[a, i], 0, 1)
    col = np.where(dispo, W.sum(2), np.nan)
    col[dispo & ~np.isfinite(rev)] = np.nan
    return {"Z_etat": Z, "W_etat": W}, col
