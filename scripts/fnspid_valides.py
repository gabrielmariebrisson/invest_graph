"""Cours FNSPID (Yahoo, 1999 → 2023) des membres radiés restés sans cours, validés par les prix CRSP (base BCS).

FNSPID publie des clôtures ajustées des splits (« close ») et des dividendes (« adj close »), sans les dates de split,
sous le symbole du jour : un symbole réutilisé peut porter l'historique d'une autre société. Validation, pour chaque
membre sans cours (univers_symboles, mode sans_cours, sans série Tiingo valide) :
- on cherche parmi les PERMNO de la base BCS celui dont le rapport prix CRSP / clôture FNSPID, aux fins de trimestre
  de la période d'appartenance à l'indice, est constant par paliers (les paliers = splits postérieurs, rapport ≥ 1,
  décroissant dans le temps) : au moins 4 trimestres, 90 % des trimestres à moins de 3 % d'un palier ;
- un seul PERMNO doit passer ;
- identité : pour une sortie par rachat, faillite ou renommage, le PERMNO doit cesser dans les 200 jours suivant la
  sortie (sinon c'est l'acquéreur ou le nouvel utilisateur du symbole : J.P. Morgan & Co 2000 ← JPMorgan Chase,
  Allergan Inc ← Actavis) ;
- la série est gardée sur la période d'appartenance (± 400 jours pour les signaux).
Seconde référence (29/11/2026) : cours implicites des 13F par CUSIP (donnees/derive/cours_13f.parquet, médiane des
gérants, 1999 → 2026), mêmes règles, quand CRSP ne conclut pas (CRSP de la base BCS s'arrête en 2013 : WestRock,
Frontier, First Republic… étaient rejetés faute de référence, pas parce que la série était fausse). Un CUSIP désigne un
titre précis, MAIS une série peut coller au CUSIP d'une autre société de la même fusion (Yahoo range l'historique de
Dow Chemical sous « DD », celui de Tyco sous « JCI ») : l'émetteur du CUSIP (NAMEOFISSUER des 13F SEC, 2013+) doit
porter le nom SEC actuel ou ancien du membre ; CUSIP sans nom connu → refusé ; couverture ≥ 40 % des trimestres ; identité :
le CUSIP doit cesser d'apparaître dans les 13F dans les 200 jours suivant une sortie par rachat, faillite, renommage.
Sorties : donnees/derive/prix_fnspid.parquet (format des cours : date, ticker « F:<symbole> », o, c, cs, v, split = 1 ;
cs = clôture ajustée des splits, la capitalisation se calcule par la formule CRSP × évolution du cours, sans splits)
et donnees/derive/fnspid_valides.csv (symbole, permno, trimestres, statut).
"""
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import tiingo  # noqa: E402
from ig.donnees.univers import SUFFIXE, base_symbole  # noqa: E402

PALIERS = np.log(np.array(sorted({a * b * c for a in (1, 1.5, 2, 3, 4, 5, 10) for b in (1, 1.5, 2, 3, 4)
                                  for c in (1, 2, 3)})))


VIDES = {"INC", "CORP", "CO", "COMPANY", "CORPORATION", "LTD", "PLC", "HLDGS", "HOLDINGS", "HOLDING", "GROUP", "GRP",
         "THE", "NEW", "COM", "CL", "A", "B", "DEL", "NV", "SA", "AG", "LP", "LLC", "INTL", "INTERNATIONAL", "&", "AND",
         "OF", "TR", "TRUST", "SHS", "ORD"}


def jetons(n):
    return [t for t in re.sub(r"[^A-Z0-9 ]", " ", str(n).upper()).split() if t not in VIDES]


GENERIQUES = {"AMERICAN", "AMERICA", "ENERGY", "FINANCIAL", "COMMUNICATIONS", "TECHNOLOGIES", "TECHNOLOGY", "SYSTEMS",
              "INDUSTRIES", "SERVICES", "RESOURCES", "PRODUCTS", "NATIONAL", "GENERAL", "UNITED", "FIRST", "BANCORP",
              "PHARMACEUTICALS", "HEALTH", "HEALTHCARE", "CAPITAL", "PARTNERS", "ENTERPRISES", "SOLUTIONS", "BRANDS",
              "STORES", "FOODS", "PETROLEUM", "CHEMICAL", "CHEMICALS", "INSURANCE", "ELECTRIC", "POWER", "GLOBAL",
              "WORLDWIDE", "PACIFIC", "SOUTHERN", "NORTHERN", "WESTERN", "EASTERN", "REALTY", "PROPERTIES", "MEDICAL",
              "MOTORS", "SCIENCES", "LABORATORIES", "INVESTMENT", "MANAGEMENT", "STATES", "HOMES", "OFFSHORE"}


def meme_nom(a, b):
    """Même société ? Premier mot significatif égal, ou préfixe (≥ 4 lettres : « CHEM » / « CHEMICAL »), ou deux mots
    accolés (« DU PONT » = « DUPONT »). Écarte Dow Chemical pour DuPont, Tyco pour Johnson Controls."""
    x, y = jetons(a), jetons(b)
    if not x or not y:
        return False
    for u, v in ((x, y), (y, x)):
        if u[0] == v[0] or (len(u[0]) >= 4 and len(v[0]) >= 4 and (u[0].startswith(v[0]) or v[0].startswith(u[0]))):
            return True
        if len(u) > 1 and u[0] + u[1] == v[0]:
            return True
    # mot distinctif commun (≥ 5 lettres, non générique) : « NEMOURS »
    return bool({t for t in x if len(t) >= 5 and t not in GENERIQUES} & {t for t in y if len(t) >= 5 and t not in GENERIQUES})


def noms_cusip():
    """CUSIP (8) → noms d'émetteur des 13F de la SEC (2013+), mis en cache."""
    import glob
    cache = chemin("donnees", "derive", "noms_cusip_13f.parquet")
    if os.path.exists(cache):
        d = pd.read_parquet(cache)
    else:
        parts = []
        for f in sorted(glob.glob(chemin("donnees", "brut", "sec_13f", "*.zip"))):
            z = zipfile.ZipFile(f)
            n = [x for x in z.namelist() if "INFOTABLE" in x.upper()][0]
            x = pd.read_csv(z.open(n), sep="\t", usecols=["NAMEOFISSUER", "CUSIP"], dtype=str, on_bad_lines="skip")
            x["cusip8"] = x["CUSIP"].str.upper().str[:8]
            parts.append(x.groupby(["cusip8", "NAMEOFISSUER"]).size().reset_index(name="n"))
        d = pd.concat(parts).groupby(["cusip8", "NAMEOFISSUER"], as_index=False)["n"].sum()
        d.to_parquet(cache, index=False)
    d = d.sort_values("n", ascending=False)
    return {c: list(g["NAMEOFISSUER"].head(3)) for c, g in d.groupby("cusip8")}


def noms_membre(cik, z_sub, extra=()):
    """Noms SEC actuel et anciens (submissions) + noms de la table des sorties."""
    out = [x for x in extra if isinstance(x, str)]
    try:
        import orjson
        j = orjson.loads(z_sub.read("CIK%010d.json" % int(cik)))
        out.append(j.get("name", ""))
        out += [f.get("name", "") for f in j.get("formerNames", [])]
    except (KeyError, ValueError, TypeError):
        pass
    return out


def chercher(s, ref, r, fin_ref, reutilise, couv=0.0, noms=None, noms_ref=None):
    """Série de clôtures s → (statut, identifiant de la référence, trimestres) : un seul identifiant (PERMNO ou
    CUSIP) dont le rapport cours de référence / clôture est constant par paliers (splits) sur la période d'appartenance."""
    q = ref.index[(ref.index >= r.premier) & (ref.index <= r.dernier)]
    nos = np.log(s.reindex(q, method="ffill", tolerance=pd.Timedelta(days=6)))
    ok = nos.notna()
    if ok.sum() < 4:
        return "trop_court", None, int(ok.sum())
    e = ref.loc[q[ok]].sub(nos[ok], axis=0)                          # log(prix de référence / clôture FNSPID)
    e = e.loc[:, e.notna().sum() >= 4]
    pals = PALIERS if noms_ref is None else PALIERS_2
    dist = np.abs(e.values[:, :, None] - pals[None, None, :]).min(2)
    frac = pd.Series(np.nanmean(np.where(np.isfinite(e.values), dist < np.log(1.03), np.nan), 0), index=e.columns)
    nq = e.notna().sum()
    # couverture (13F) : au moins 60 % des trimestres d'appartenance vus par la référence
    cand = frac[(frac >= 0.9) & (nq >= max(4, couv * ok.sum()))]
    if noms_ref is not None:                       # 13F : l'émetteur du CUSIP doit porter le nom du membre
        cand = cand[[any(meme_nom(a, b) for a in noms_ref.get(c, []) for b in noms) for c in cand.index]]
    bons = []
    for pm in cand.index:
        v = e[pm].dropna().values
        if noms_ref is None:                       # CRSP : règle d'origine (splits seulement, rapport ≥ 1, décroissant)
            pal = PALIERS[np.abs(v[:, None] - PALIERS[None, :]).argmin(1)]
            if (v > -np.log(1.03)).all() and (np.diff(pal) <= 1e-9).all() and len(np.unique(pal)) <= 3:
                bons.append(pm)
        else:                                      # 13F + nom vérifié : regroupements d'actions admis (Frontier 1:15)
            pal = PALIERS_2[np.abs(v[:, None] - PALIERS_2[None, :]).argmin(1)]
            proche = np.abs(v - pal) < np.log(1.03)           # trimestres bruités des 13F ignorés (≤ 10 %, cf. frac)
            p_ = pal[proche]
            if len(np.unique(p_)) <= 3 and (np.diff(p_) != 0).sum() <= 2:
                bons.append(pm)
    if len(bons) != 1:
        return ("aucun" if not bons else "ambigu"), None, int(ok.sum())
    pm = bons[0]
    if reutilise and fin_ref[pm] > r.dernier + pd.Timedelta(days=200):
        return "autre_societe", pm, int(nq[pm])
    return "valide", pm, int(nq[pm])


PALIERS_2 = np.concatenate([-PALIERS[::-1], PALIERS])   # splits et regroupements d'actions


def main():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    _, sym2t, _ = tiingo.charger_valides(u)
    m = u[(u["mode"] == "sans_cours") & ~u["symbole"].isin(set(sym2t))].copy()
    z = zipfile.ZipFile(chemin("donnees", "brut", "fnspid", "full_history.zip"))
    fich = {n.split("/")[-1][:-4].upper(): n for n in z.namelist() if n.endswith(".csv") and "MACOSX" not in n}
    o = pd.read_parquet(chemin("donnees", "brut", "bcs_13f", "out_scrape.parquet"),
                        columns=["rdate", "permno", "prc", "shares_outstanding"]).drop_duplicates(["rdate", "permno"])
    o["rdate"] = pd.to_datetime(o["rdate"].astype(str), format="%Y%m%d")
    o = o[(o["prc"].abs() > 0) & (o["shares_outstanding"] > 0)]
    crsp = np.log(o.pivot(index="rdate", columns="permno", values="prc").abs())
    fin_perm = o.groupby("permno")["rdate"].max()
    c13 = pd.read_parquet(chemin("donnees", "derive", "cours_13f.parquet"))
    c13 = c13[(c13["cours_13f"] > 0) & (c13["n"] >= 2)]                 # au moins 2 gérants : moins de bruit
    ref13 = np.log(c13.pivot_table(index="rdate", columns="cusip8", values="cours_13f", aggfunc="first"))
    ref13.index = pd.to_datetime(ref13.index)
    fin13 = c13.groupby("cusip8")["rdate"].max().pipe(pd.to_datetime)
    ncu = noms_cusip()
    z_sub = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    so = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    noms_sortie = {r_.symbole: (r_.nom_sec, r_.nom_wiki) for r_ in so.itertuples()}
    motif = dict(zip(*pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))[["symbole", "motif"]].values.T))
    lignes, series = [], []
    for r in m.itertuples():
        b = base_symbole(r.symbole).replace(".", "-").upper()
        f = fich.get(b) or fich.get(b.replace("-", "."))
        if f is None:
            lignes.append((r.symbole, None, 0, "absent", None, None))
            continue
        d = pd.read_csv(z.open(f))
        d["date"] = pd.to_datetime(d["date"])
        d = d[(d["close"] > 0) & (d["open"] >= 0)].sort_values("date").drop_duplicates("date")
        s = d.set_index("date")["close"]
        reutilise = motif.get(r.symbole) in ("rachat", "faillite", "renommage") or bool(SUFFIXE.match(r.symbole))
        statut, pm, nq_ = chercher(s, crsp, r, fin_perm, reutilise)
        ref = "crsp"
        if statut != "valide":                                         # seconde référence : cours 13F par CUSIP
            nm = noms_membre(r.cik, z_sub, noms_sortie.get(r.symbole, ())) if pd.notna(getattr(r, "cik", np.nan)) \
                else [x for x in noms_sortie.get(r.symbole, ()) if isinstance(x, str)]
            st2, pm2, nq2 = chercher(s, ref13, r, fin13, reutilise, couv=0.4, noms=nm, noms_ref=ncu)
            if st2 == "valide":
                statut, pm, nq_, ref = st2, pm2, nq2, "13f"
            elif statut in ("trop_court", "aucun"):
                statut = st2 if st2 != "trop_court" else statut
        if statut != "valide":
            lignes.append((r.symbole, pm if ref == "crsp" else None, nq_, statut, ref, pm if ref == "13f" else None))
            continue
        # le PERMNO sert à la capitalisation (CRSP) ; une série validée par 13F n'en a pas : CUSIP à part,
        # capitalisation par les actions SEC (repli du panneau)
        lignes.append((r.symbole, pm if ref == "crsp" else None, nq_, "valide", ref, pm if ref == "13f" else None))
        g = d[(d["date"] >= r.premier - pd.Timedelta(days=400)) & (d["date"] <= r.dernier + pd.Timedelta(days=5))]
        fac = (g["adj close"] / g["close"]).values
        niveau = 1.0
        if ref == "13f":
            # cours FNSPID ajustés des splits POSTÉRIEURS (Frontier : regroupement 1:15 de 2017) → niveau nominal de
            # l'époque, par le rapport cours 13F / clôture mesuré sur la période ; un seul palier exigé (pas de date
            # de split à deviner) ; la capitalisation se calcule alors par les actions SEC × cours nominal
            q_ = ref13.index[(ref13.index >= r.premier) & (ref13.index <= r.dernier)]
            e_ = (ref13.loc[q_, pm] - np.log(s.reindex(q_, method="ffill", tolerance=pd.Timedelta(days=6)))).dropna()
            pal_ = PALIERS_2[np.abs(e_.values[:, None] - PALIERS_2[None, :]).argmin(1)]
            pal_ = pal_[np.abs(e_.values - pal_) < np.log(1.03)]
            if len(np.unique(pal_)) != 1:
                lignes[-1] = (r.symbole, None, nq_, "paliers_multiples", ref, pm)
                continue
            niveau = float(np.exp(pal_[0]))
        g = g.assign(open=g["open"] * niveau, close=g["close"] * niveau, **{"adj close": g["adj close"] * niveau})
        series.append(pd.DataFrame({"date": g["date"].values, "ticker": "F:" + r.symbole, "o": g["open"].values * fac,
                                    "c": g["adj close"].values, "cs": g["close"].values, "v": g["volume"].values,
                                    "split": 1.0}))
    ctl = pd.DataFrame(lignes, columns=["symbole", "permno", "trimestres", "statut", "reference", "cusip8"])
    ctl.to_csv(chemin("donnees", "derive", "fnspid_valides.csv"), index=False)
    if series:
        pd.concat(series, ignore_index=True).to_parquet(chemin("donnees", "derive", "prix_fnspid.parquet"))
    print(ctl["statut"].value_counts().to_dict())
    print(ctl[ctl["statut"] == "valide"].to_string(index=False))


if __name__ == "__main__":
    main()
