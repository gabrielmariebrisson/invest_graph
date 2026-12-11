"""Contrôle des séries de cours et des PERMNO par les prix CRSP trimestriels de la base BCS (1999 T1 → 2017 T3).

Pour chaque entité du panneau ayant un PERMNO : cours brut (clôture non ajustée × splits ultérieurs) au dernier jour
de bourse ≤ fin de trimestre, comparé au prix CRSP |prc| du même PERMNO. Écart médian > 3 % → série de cours d'une
autre société ou PERMNO faux. Pour chaque entité en écart, on cherche le PERMNO dont les prix concordent.
Sortie : resultats/verification/controle_cours_crsp.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees import prix, tiingo  # noqa: E402


def cours_bruts_toutes():
    cfg = charger_config()
    a = prix.charger_actions(chemin(cfg["donnees"]["prix"]))
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    t, _, _ = tiingo.charger_valides(u)
    a = pd.concat([a, t], ignore_index=True)
    a["date"] = pd.to_datetime(a["date"])
    out = {}
    for tk, g in a.groupby("ticker"):
        g = g.sort_values("date")
        spl = np.nan_to_num(g["split"].values.astype(float), nan=1.0)
        spl[spl == 0] = 1.0
        apres = np.append(np.cumprod(spl[::-1])[::-1][1:], 1.0)        # splits strictement postérieurs
        out[tk] = pd.Series(g["cs"].values * apres, index=g["date"].values)
    return out


def main():
    o = pd.read_parquet(chemin("donnees", "brut", "bcs_13f", "out_scrape.parquet"),
                        columns=["rdate", "permno", "prc"]).drop_duplicates(["rdate", "permno"])
    o["rdate"] = pd.to_datetime(o["rdate"].astype(str), format="%Y%m%d")
    o["prc"] = o["prc"].abs()
    o = o[o["prc"] > 0]
    crsp = o.pivot(index="rdate", columns="permno", values="prc")
    pt = pd.read_csv(chemin("donnees", "derive", "permno_ticker.csv")).dropna(subset=["permno"])
    cb = cours_bruts_toutes()
    lignes = []
    for r in pt.itertuples():
        s = cb.get(r.ticker if not r.ticker.startswith("T:") else r.ticker)
        if s is None or int(r.permno) not in crsp:
            continue
        c = crsp[int(r.permno)].dropna()
        nos = s.reindex(c.index, method="ffill", tolerance=pd.Timedelta(days=6))
        ok = nos.notna() & (nos > 0)
        if ok.sum() < 2:
            continue
        e = np.log(nos[ok] / c[ok])
        lignes.append((r.ticker, int(r.permno), r.statut, int(ok.sum()), float(np.median(np.abs(e))),
                       float((np.abs(e) > np.log(1.03)).mean()), str(c[ok].index.min().date()),
                       str(c[ok].index.max().date())))
    d = pd.DataFrame(lignes, columns=["ticker", "permno", "statut", "n", "ecart_median", "part_ecarts",
                                      "debut", "fin"])
    # pour les entités en écart : PERMNO dont les prix concordent le mieux sur les mêmes trimestres
    meilleur = []
    for r in d[d["ecart_median"] > np.log(1.03)].itertuples():
        s = cb[r.ticker]
        nos = s.reindex(crsp.index, method="ffill", tolerance=pd.Timedelta(days=6))
        m = nos.notna() & (nos > 0)
        err = np.abs(np.log(crsp[m].div(nos[m], axis=0)))
        n_ok = (err < np.log(1.02)).sum()
        cand = n_ok[n_ok >= max(3, 0.8 * m.sum())].sort_values(ascending=False)
        meilleur.append((r.ticker, ";".join(str(int(x)) for x in cand.index[:3])))
    d = d.merge(pd.DataFrame(meilleur, columns=["ticker", "permno_concordant"]), on="ticker", how="left")
    d.to_csv(chemin("resultats", "verification", "controle_cours_crsp.csv"), index=False)
    print("%d entités contrôlées ; %d en écart (> 3 %% en médiane)" % (len(d), (d["ecart_median"] > np.log(1.03)).sum()))
    print(d[d["ecart_median"] > np.log(1.03)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
