"""Gérants 13F comme nœuds « fonds » (plan/09 §3.1) et attributs des entreprises qui en découlent.

Par gérant et trimestre, sur les membres du S&P 500 détenus (positions_13f.parquet) :
- actif = Σ actions × cours brut à la date du portefeuille ;
- rotation (churn, Gaspar, Massa & Matos 2005) = ½ Σ |actions_t − actions_{t−1} ajustées des splits| × cours_t /
  moyenne(actif_t, actif_{t−1}) ;
- flux = (actif_t − Σ actions_{t−1} ajustées × cours_t) / actif_{t−1} (argent entrant ou sortant, hors effet de prix).
Par entreprise et trimestre : rotation et flux moyens de ses détenteurs, pondérés par la valeur détenue
(investisseurs de court terme : Gaspar et al. ; pression des flux : Coval & Stafford 2007, Lou 2012).
Datation : portefeuille + 45 jours (appliqué dans le panneau). Sorties :
  donnees/derive/gerants_trimestres.parquet   (gerant, rdate, actif, n_titres, rotation, flux)
  donnees/derive/detenteurs_trimestres.parquet (ticker, rdate, rotation_detenteurs, flux_detenteurs)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees import prix, tiingo  # noqa: E402


def series_cours():
    """ticker → DataFrame (date, brut, facteur cumulé des splits postérieurs)."""
    cfg = charger_config()
    a = prix.charger_actions(chemin(cfg["donnees"]["prix"]))
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    t, _, _ = tiingo.charger_valides(u)
    fp = chemin("donnees", "derive", "prix_fnspid.parquet")
    fk = chemin("donnees", "derive", "prix_kaggle.parquet")       # radiés retrouvés (scripts/cours_kaggle.py)
    morceaux = [a, t] + [pd.read_parquet(f_) for f_ in (fp, fk) if os.path.exists(f_)]
    a = pd.concat(morceaux, ignore_index=True)
    a["date"] = pd.to_datetime(a["date"])
    out = {}
    for tk, g in a.groupby("ticker"):
        g = g.sort_values("date").drop_duplicates("date")
        spl = np.nan_to_num(g["split"].values.astype(float), nan=1.0)
        spl[spl == 0] = 1.0
        apres = np.append(np.cumprod(spl[::-1])[::-1][1:], 1.0)
        out[tk] = pd.DataFrame({"brut": g["cs"].values * apres, "apres": apres}, index=g["date"].values)
    return out


def main():
    pos = pd.read_parquet(chemin("donnees", "derive", "positions_13f.parquet"),
                          columns=["gerant", "ticker", "rdate", "actions"])
    pos = pos.groupby(["gerant", "ticker", "rdate"], as_index=False)["actions"].sum()
    rdates = pd.DatetimeIndex(sorted(pos["rdate"].unique()))
    cs = series_cours()
    px, ap = {}, {}
    for tk in pos["ticker"].unique():
        s = cs.get(tk)
        if s is None:
            continue
        r = s.reindex(rdates, method="ffill", tolerance=pd.Timedelta(days=6))
        px[tk], ap[tk] = r["brut"].values, r["apres"].values
    k_rd = {r: k for k, r in enumerate(rdates)}
    pos["k"] = pos["rdate"].map(k_rd)
    pos = pos[pos["ticker"].isin(px)]
    pos["prix"] = [px[t][k] for t, k in zip(pos["ticker"], pos["k"])]
    pos["apres"] = [ap[t][k] for t, k in zip(pos["ticker"], pos["k"])]
    pos = pos[np.isfinite(pos["prix"]) & (pos["prix"] > 0)]
    pos["valeur"] = pos["actions"] * pos["prix"]
    # trimestre précédent du même gérant, actions ramenées aux splits du trimestre courant
    prec = pos[["gerant", "ticker", "k", "actions", "apres"]].copy()
    prec["k"] = prec["k"] + 1
    prec = prec.rename(columns={"actions": "actions_prec", "apres": "apres_prec"})
    m = pos.merge(prec, on=["gerant", "ticker", "k"], how="outer")
    m = m.merge(pos[["ticker", "k", "prix", "apres"]].drop_duplicates(["ticker", "k"]).rename(
        columns={"prix": "prix_t", "apres": "apres_t"}), on=["ticker", "k"], how="left")
    m["actions"] = m["actions"].fillna(0.0)
    m["actions_prec"] = m["actions_prec"].fillna(0.0)
    adj = (m["apres_prec"] / m["apres_t"]).where(m["apres_t"] > 0, 1.0).fillna(1.0)
    m["actions_prec_aj"] = m["actions_prec"] * adj
    m = m[np.isfinite(m["prix_t"])]
    m["achat_vente"] = (m["actions"] - m["actions_prec_aj"]).abs() * m["prix_t"]
    m["valeur_prec_au_prix_t"] = m["actions_prec_aj"] * m["prix_t"]
    g = m.groupby(["gerant", "k"]).agg(achat_vente=("achat_vente", "sum"),
                                       v_prec_t=("valeur_prec_au_prix_t", "sum")).reset_index()
    act = pos.groupby(["gerant", "k"]).agg(actif=("valeur", "sum"), n_titres=("ticker", "nunique")).reset_index()
    g = g.merge(act, on=["gerant", "k"], how="left")
    act_prec = act[["gerant", "k", "actif"]].rename(columns={"actif": "actif_prec"})
    act_prec["k"] = act_prec["k"] + 1
    g = g.merge(act_prec, on=["gerant", "k"], how="left")
    ok = g["actif"].notna() & g["actif_prec"].notna() & (g["actif_prec"] > 0)
    g = g[ok]
    g["rotation"] = 0.5 * g["achat_vente"] / (0.5 * (g["actif"] + g["actif_prec"]))
    g["flux"] = (g["actif"] - g["v_prec_t"]) / g["actif_prec"]
    g["flux"] = g["flux"].clip(-1, 3)
    g["rdate"] = rdates[g["k"].values]
    g[["gerant", "rdate", "actif", "n_titres", "rotation", "flux"]].to_parquet(
        chemin("donnees", "derive", "gerants_trimestres.parquet"), index=False)
    # par entreprise : moyennes pondérées par la valeur détenue
    e = pos.merge(g[["gerant", "k", "rotation", "flux"]], on=["gerant", "k"], how="inner")
    e["wr"] = e["valeur"] * e["rotation"]
    e["wf"] = e["valeur"] * e["flux"]
    f = e.groupby(["ticker", "k"]).agg(v=("valeur", "sum"), wr=("wr", "sum"), wf=("wf", "sum")).reset_index()
    f["rotation_detenteurs"] = f["wr"] / f["v"]
    f["flux_detenteurs"] = f["wf"] / f["v"]
    f["rdate"] = rdates[f["k"].values]
    f[["ticker", "rdate", "rotation_detenteurs", "flux_detenteurs"]].to_parquet(
        chemin("donnees", "derive", "detenteurs_trimestres.parquet"), index=False)
    # nœuds « fonds » : les 100 plus gros gérants de chaque trimestre (actif en membres du S&P), leur état et la part
    # de chaque entreprise qu'ils détiennent (en valeur 13F de l'entreprise)
    top = g.sort_values("actif", ascending=False).groupby("k").head(100).copy()
    top["rang"] = top.groupby("k")["actif"].rank(ascending=False, method="first").astype(int) - 1
    top["rdate"] = rdates[top["k"].values]
    top[["rdate", "rang", "gerant", "actif", "rotation", "flux"]].to_parquet(
        chemin("donnees", "derive", "fonds_top.parquet"), index=False)
    tot_e = pos.groupby(["ticker", "k"])["valeur"].sum().rename("v_tot").reset_index()
    tp = pos.merge(top[["gerant", "k", "rang"]], on=["gerant", "k"]).merge(tot_e, on=["ticker", "k"])
    tp["part"] = tp["valeur"] / tp["v_tot"]
    tp["rdate"] = rdates[tp["k"].values]
    tp[["rdate", "rang", "ticker", "part"]].to_parquet(chemin("donnees", "derive", "fonds_top_positions.parquet"),
                                                       index=False)
    print("gérants-trimestres : %d ; rotation médiane %.3f ; flux médian %.3f"
          % (len(g), g["rotation"].median(), g["flux"].median()))
    print("entreprises-trimestres : %d ; rotation des détenteurs : %s" % (
        len(f), f["rotation_detenteurs"].describe()[["25%", "50%", "75%"]].round(3).to_dict()))


if __name__ == "__main__":
    main()
