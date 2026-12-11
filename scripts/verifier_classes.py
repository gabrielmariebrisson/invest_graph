"""Vérification indépendante des PERMNO douteux (classes d'actions, cas ambigus) par le volume en dollars.

Deux classes d'une même société ont un momentum presque identique, mais des volumes différents. OSAP publie
DolVol(t) = log(volume × prix) du mois t−2 (CRSP). On calcule la même quantité avec nos cours, puis, pour chaque
ticker douteux, on compare les 3 PERMNO dont le momentum est le plus corrélé : le bon PERMNO est celui dont le
niveau de DolVol est le plus proche du nôtre (écart moyen absolu des logarithmes).
Sortie : donnees/derive/permno_classes.csv ; met à jour permno_ticker.csv (statut « ok_volume » ou « ambigu »).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
import correspondance_permno as cp  # noqa: E402


def dolvol_nous(tickers):
    out = {}
    from ig import charger_config
    for f in glob.glob(os.path.join(chemin(charger_config()["donnees"]["prix"]), "actions_*.parquet")):
        d = pd.read_parquet(f, columns=["date", "ticker", "cs", "v"])
        d = d[d["ticker"].isin(tickers)]
        if len(d):
            out[len(out)] = d
    y = pd.concat(out.values()) if out else pd.DataFrame(columns=["date", "ticker", "cs", "v"])
    y["mois"] = pd.to_datetime(y["date"]).dt.to_period("M")
    y["dv"] = y["cs"] * y["v"]
    m = y.groupby(["ticker", "mois"])["dv"].sum().unstack(0)      # volume en dollars du mois
    return np.log(m.shift(2))                                       # décalage de deux mois, comme OSAP


def main():
    res = pd.read_csv(chemin("donnees", "derive", "permno_ticker.csv"))
    douteux = res[res["statut"].isin(["ok_classe", "ambigu"]) & ~res["ticker"].str.startswith("T:")]
    P = cp.prix_mensuels()
    M12, M6 = cp.osap()
    idx = M12.index.intersection(P.index)
    P = P.reindex(pd.period_range(idx.min() - 14, idx.max(), freq="M"))
    S12 = cp.mom(P, 11, 1).reindex(idx)
    t = pq.read_table(chemin("donnees", "brut", "osap", "Firm Level Characteristics", "Predictors.parquet"),
                      columns=["permno", "yyyymm", "DolVol"]).to_pandas()
    t = t[(t["yyyymm"] >= cp.DEBUT) & (t["yyyymm"] <= cp.FIN)]
    t["mois"] = pd.PeriodIndex(t["yyyymm"].astype(str), freq="M")
    DV = t.pivot_table(index="mois", columns="permno", values="DolVol").reindex(idx)
    surs = {"AAPL": 14593, "MSFT": 10107, "JPM": 47896}
    nous = dolvol_nous(set(douteux["ticker"]) | set(surs)).reindex(idx)
    # décalage d'unité entre nos volumes et ceux de CRSP, estimé sur des correspondances sûres
    dec = []
    for tk, p in surs.items():
        if tk in nous and p in DV:
            ok = nous[tk].notna() & DV[p].notna()
            dec.append(float((nous[tk][ok] - DV[p][ok]).median()))
    C = float(np.median(dec))
    print("décalage d'unité estimé : %.3f (sur %s)" % (C, dec))
    lignes = []
    for tk in douteux["ticker"]:
        c, _ = cp.corr_cols(S12[[tk]], M12.reindex(idx))
        top = np.argsort(-np.nan_to_num(c[0], nan=-9))[:3]
        cands = [(int(M12.columns[k]), float(c[0][k])) for k in top]
        ecarts = []
        for p, _cr in cands:
            a, b = nous.get(tk), DV.get(p)
            if a is None or b is None:
                ecarts.append(np.nan)
                continue
            ok = a.notna() & b.notna()
            dif = (a[ok] - b[ok] - C)
            # bon PERMNO : différence centrée sur 0 ET stable (même série de volumes)
            ecarts.append(float(dif.abs().median() + dif.std()) if ok.sum() >= 12 else np.nan)
        e = np.array(ecarts)
        meilleur = int(np.nanargmin(e)) if np.isfinite(e).any() else 0
        tri = np.sort(e[np.isfinite(e)])
        net = len(tri) >= 2 and tri[0] < 0.15 and tri[1] - tri[0] > 0.3
        lignes.append({"ticker": tk, "permno_momentum": cands[0][0], "permno_volume": cands[meilleur][0],
                       "candidats": ";".join("%d(c=%.4f,écart=%.2f)" % (p, cr, x) for (p, cr), x in zip(cands, e)),
                       "verdict": "ok_volume" if net else "ambigu"})
    v = pd.DataFrame(lignes)
    v.to_csv(chemin("donnees", "derive", "permno_classes.csv"), index=False)
    print(v.to_string(index=False))
    for r in v.itertuples():
        i = res.index[res["ticker"] == r.ticker][0]
        res.loc[i, "permno"] = r.permno_volume
        res.loc[i, "statut"] = r.verdict
    res.to_csv(chemin("donnees", "derive", "permno_ticker.csv"), index=False)
    print(res["statut"].value_counts().to_dict())


if __name__ == "__main__":
    main()
