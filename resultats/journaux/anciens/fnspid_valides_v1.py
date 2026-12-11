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
Sorties : donnees/derive/prix_fnspid.parquet (format des cours : date, ticker « F:<symbole> », o, c, cs, v, split = 1 ;
cs = clôture ajustée des splits, la capitalisation se calcule par la formule CRSP × évolution du cours, sans splits)
et donnees/derive/fnspid_valides.csv (symbole, permno, trimestres, statut).
"""
import os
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
    motif = dict(zip(*pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))[["symbole", "motif"]].values.T))
    lignes, series = [], []
    for r in m.itertuples():
        b = base_symbole(r.symbole).replace(".", "-").upper()
        f = fich.get(b) or fich.get(b.replace("-", "."))
        if f is None:
            lignes.append((r.symbole, None, 0, "absent"))
            continue
        d = pd.read_csv(z.open(f))
        d["date"] = pd.to_datetime(d["date"])
        d = d[(d["close"] > 0) & (d["open"] >= 0)].sort_values("date").drop_duplicates("date")
        s = d.set_index("date")["close"]
        q = crsp.index[(crsp.index >= r.premier) & (crsp.index <= r.dernier)]
        nos = np.log(s.reindex(q, method="ffill", tolerance=pd.Timedelta(days=6)))
        ok = nos.notna()
        if ok.sum() < 4:
            lignes.append((r.symbole, None, int(ok.sum()), "trop_court"))
            continue
        e = crsp.loc[q[ok]].sub(nos[ok], axis=0)                         # log(prix CRSP / clôture FNSPID)
        dist = np.abs(e.values[:, :, None] - PALIERS[None, None, :]).min(2)
        frac = pd.Series(np.nanmean(np.where(np.isfinite(e.values), dist < np.log(1.03), np.nan), 0),
                         index=e.columns)
        nq = e.notna().sum()
        cand = frac[(frac >= 0.9) & (nq >= 4)]
        # palier décroissant dans le temps (un split postérieur ne fait que baisser le rapport) et ≥ 1
        bons = []
        for pm in cand.index:
            v = e[pm].dropna().values
            pal = PALIERS[np.abs(v[:, None] - PALIERS[None, :]).argmin(1)]
            # constant par paliers : au plus 3 paliers (2 splits), un hasard sauterait d'un palier à l'autre
            if (v > -np.log(1.03)).all() and (np.diff(pal) <= 1e-9).all() and len(np.unique(pal)) <= 3:
                bons.append(pm)
        if len(bons) != 1:
            lignes.append((r.symbole, None, int(ok.sum()), "aucun" if not bons else "ambigu"))
            continue
        pm = int(bons[0])
        reutilise = motif.get(r.symbole) in ("rachat", "faillite", "renommage") or bool(SUFFIXE.match(r.symbole))
        if reutilise and fin_perm[pm] > r.dernier + pd.Timedelta(days=200):
            lignes.append((r.symbole, pm, int(nq[pm]), "autre_societe"))
            continue
        lignes.append((r.symbole, pm, int(nq[pm]), "valide"))
        g = d[(d["date"] >= r.premier - pd.Timedelta(days=400)) & (d["date"] <= r.dernier + pd.Timedelta(days=5))]
        fac = (g["adj close"] / g["close"]).values
        series.append(pd.DataFrame({"date": g["date"].values, "ticker": "F:" + r.symbole, "o": g["open"].values * fac,
                                    "c": g["adj close"].values, "cs": g["close"].values, "v": g["volume"].values,
                                    "split": 1.0}))
    ctl = pd.DataFrame(lignes, columns=["symbole", "permno", "trimestres", "statut"])
    ctl.to_csv(chemin("donnees", "derive", "fnspid_valides.csv"), index=False)
    if series:
        pd.concat(series, ignore_index=True).to_parquet(chemin("donnees", "derive", "prix_fnspid.parquet"))
    print(ctl["statut"].value_counts().to_dict())
    print(ctl[ctl["statut"] == "valide"].to_string(index=False))


if __name__ == "__main__":
    main()
