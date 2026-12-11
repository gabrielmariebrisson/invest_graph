"""plan/10 C1 : nouvel échantillon manuel (graine 8122026, différente de 29112026) — 10 % des membres disponibles
dans 10 mois de décision (fin 2009, 2010, 2012, 2014, 2016, 2018, 2020, 2021, 2022, 2023), stratifié par source du
cours (Yahoo / Tiingo « T » / FNSPID « F » / Kaggle et WIKI « K ») et par tercile de capitalisation du mois.
2023 : DONNÉES DU GRAPHE seulement (aucune performance lue ; rendements verrouillés par ig/periodes.py).
Sortie : resultats/verification/echantillon_c.csv (lot, mois, date_decision, entite, ticker, symbole, cik,
source_cours, tercile_cap, cap_md) ; lot = répartition entre agents vérificateurs (1 à 5).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

MOIS = ["2009-12", "2010-12", "2012-12", "2014-12", "2016-12", "2018-12", "2020-12", "2021-12", "2022-12", "2023-12"]
GRAINE = 8122026
PART = 0.10


def main():
    meta = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
    z = np.load(chemin("donnees", "derive", "panneau.npz"), mmap_mode="r")
    dispo, cap = np.asarray(z["dispo"]).astype(bool), np.asarray(z["cap"])
    tick, mois, dates = meta["tickers"], meta["mois"], meta["dates_decision"]
    sym_mois = meta["symbole_du_mois"]
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    so = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    cik_de = {k: v for k, v in zip(so["symbole"], so["cik"]) if pd.notna(v)}     # radiés : CIK des sorties
    cik_de.update({k: v for k, v in zip(u["symbole"], u["cik"]) if pd.notna(v)})
    k_ = set(pd.read_parquet(chemin("donnees", "derive", "prix_kaggle.parquet"), columns=["ticker"])["ticker"].str[2:])
    from ig.donnees import tiingo
    _, sym2t, _ = tiingo.charger_valides(u)
    fv = pd.read_csv(chemin("donnees", "derive", "fnspid_valides.csv"))
    f_ = set(fv.loc[fv["statut"] == "valide", "symbole"])
    rng = np.random.default_rng(GRAINE)
    lignes = []
    for m in MOIS:
        a = mois.index(m)
        ents = np.where(dispo[a])[0]
        sm = sym_mois.get(m, {})
        d = pd.DataFrame({"entite": ents, "ticker": [tick[i] for i in ents],
                          "symbole": [sm.get(str(i), tick[i]) for i in ents], "cap_md": cap[a, ents] / 1e9})
        d["source_cours"] = ["K" if s in k_ else "T" if s in sym2t else "F" if s in f_ else "Y" for s in d["symbole"]]
        d["tercile_cap"] = pd.qcut(d["cap_md"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
        n = max(1, int(round(PART * len(d))))
        # stratifié : chaque strate (source × tercile) reçoit sa part, au moins 1 si elle existe (radiés rares)
        pris = []
        for _, g in d.groupby(["source_cours", "tercile_cap"]):
            k = max(1, int(round(n * len(g) / len(d))))
            pris.append(g.iloc[rng.choice(len(g), size=min(k, len(g)), replace=False)])
        e = pd.concat(pris)
        e.insert(0, "date_decision", dates[a])
        e.insert(0, "mois", m)
        lignes.append(e)
    out = pd.concat(lignes, ignore_index=True)
    out["cik"] = [cik_de.get(s) for s in out["symbole"]]
    out["lot"] = rng.permutation(np.arange(len(out)) % 5) + 1
    f = chemin("resultats", "verification", "echantillon_c.csv")
    out.to_csv(f, index=False)
    print(out.groupby("mois").size().to_string())
    print(out.groupby("source_cours").size().to_string())
    print("total %d nœuds ; %s" % (len(out), f))


if __name__ == "__main__":
    main()
