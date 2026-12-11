"""Diagnostic cas par cas du nombre d'actions utilisé pour la capitalisation du panneau.

Compare, chaque mois, le nombre d'actions implicite du panneau (cap_firme / cours brut) au nombre publié par la SEC
connu à la date (page de garde dei, bilan) et au total déclaré dans les 13F. Les écarts sont regroupés en épisodes
(même titre, mois consécutifs) avec les 8-K autour du début de l'épisode (2.01 acquisition, 3.02 émission…).
Aucune correction automatique. Sortie : resultats/verification/diagnostic_actions.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from ig.donnees import sec  # noqa: E402
from diagnostic_13f import cours_bruts  # noqa: E402

SEUIL = np.log(1.5)


def main():
    p = np.load(chemin("donnees", "derive", "panneau.npz"))
    m = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
    t, mois = m["tickers"], m["mois"]
    dates = pd.to_datetime(m["dates_decision"])
    yahoo = [x for x in t if not x.startswith("T:")]
    cb = cours_bruts(yahoo, list(dates))
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet")).drop_duplicates("symbole")
    cik_de = dict(zip(u["symbole"], u["cik"]))
    f = pd.read_parquet(chemin("donnees", "derive", "sec_faits.parquet"))
    par_cik = dict(tuple(f[f["cle"].isin(["sh_dei", "sh"])].groupby("cik")))
    pos = pd.read_parquet(chemin("donnees", "derive", "positions_13f.parquet"), columns=["ticker", "rdate", "actions"])
    t13 = pos.groupby(["ticker", pos["rdate"].dt.strftime("%Y-%m")])["actions"].sum().to_dict()
    h = pd.read_parquet(chemin("donnees", "derive", "huit_k_index.parquet"))
    h["date"] = pd.to_datetime(h["date"])
    lignes = []
    for i, tk in enumerate(t):
        if tk.startswith("T:") or tk not in cik_de or pd.isna(cik_de[tk]):
            continue
        cik = int(cik_de[tk])
        g = par_cik.get(cik)
        if g is None:
            continue
        dei = sec.connue_a(sec.series_cle(g, "sh_dei"), dates)[0]
        bil = sec.connue_a(sec.series_cle(g, "sh"), dates)[0]
        for a in range(len(mois)):
            if not p["dispo"][a, i]:
                continue
            pr = cb.get((tk, dates[a]))
            if not pr:
                continue
            impl = p["cap_firme"][a, i] / pr
            ref = dei[a] if np.isfinite(dei[a]) else bil[a]
            if not (np.isfinite(ref) and impl > 0):
                continue
            r = ref / impl
            if abs(np.log(r)) > SEUIL:
                lignes.append({"ticker": tk, "cik": cik, "a": a, "mois": mois[a], "panneau_M": impl / 1e6,
                               "dei_M": dei[a] / 1e6, "bilan_M": bil[a] / 1e6,
                               "f13_M": t13.get((tk, mois[a]), np.nan) / 1e6, "ratio": r,
                               "poids": float(p["w_idx"][a, i])})
    d = pd.DataFrame(lignes).sort_values(["ticker", "a"])
    d["episode"] = (d.groupby("ticker")["a"].diff() != 1).cumsum()
    ep = d.groupby("episode").agg(ticker=("ticker", "first"), cik=("cik", "first"), debut=("mois", "first"),
                                  fin=("mois", "last"), mois_n=("mois", "size"), panneau_M=("panneau_M", "median"),
                                  dei_M=("dei_M", "median"), bilan_M=("bilan_M", "median"), f13_M=("f13_M", "median"),
                                  ratio=("ratio", "median"), poids_max=("poids", "max"))

    def items(r):
        d0 = pd.Timestamp(r.debut + "-01")
        x = h[(h["cik"] == r.cik) & (h["date"] >= d0 - pd.DateOffset(months=6)) & (h["date"] < d0 + pd.DateOffset(months=1))]
        return ",".join(sorted({j.strip() for v in x["items"].dropna() for j in str(v).split(",")}
                               & {"1.01", "2.01", "3.02", "3.03", "5.03"}))
    ep["huit_k"] = [items(r) for r in ep.itertuples()]
    ep["f13_suit"] = np.where(np.abs(np.log(ep["f13_M"] / ep["dei_M"])) < np.abs(np.log(ep["f13_M"] / ep["panneau_M"])),
                              "SEC", "panneau")
    ep.loc[ep["f13_M"].isna() | ep["dei_M"].isna(), "f13_suit"] = "?"
    ep.to_csv(chemin("resultats", "verification", "diagnostic_actions.csv"), index=False)
    pd.set_option("display.width", 250)
    print("%d mois-titres en écart > x1,5 ; %d épisodes ; %d titres ; 13F suit : %s" % (
        len(d), len(ep), ep["ticker"].nunique(), ep["f13_suit"].value_counts().to_dict()))
    print(ep.sort_values("poids_max", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
