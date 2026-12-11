"""Construit donnees/derive/liens_nommes.parquet (arêtes nommées datées) et un échantillon de contrôle des
rapprochements de noms (resultats/verification/rapprochements_noms.csv)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import liens_nommes, predecesseurs  # noqa: E402


def main():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet")).dropna(subset=["cik"])
    s = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv")).dropna(subset=["cik"])
    c2t = {}
    for sym, cik in list(zip(u["symbole"], u["cik"])) + [("T:" + a, b) for a, b in zip(s["symbole"], s["cik"])]:
        c2t.setdefault(int(cik), sym)
    p = predecesseurs.charger()
    for r in p.itertuples():
        if int(r.cik_nouveau) in c2t:
            c2t.setdefault(int(r.cik_ancien), c2t[int(r.cik_nouveau)])
    liens, corr = liens_nommes.construire(set(c2t), c2t)
    liens.to_parquet(chemin("donnees", "derive", "liens_nommes.parquet"), index=False)
    r = pd.DataFrame([(m, c, c2t.get(c)) for m, c in corr.items() if c], columns=["membre", "cik", "ticker"])
    r.to_csv(chemin("resultats", "verification", "rapprochements_noms.csv"), index=False)
    liens["annee"] = liens["accepted"].dt.year
    paires = liens.drop_duplicates(["type", "cik", "cik_cible", "annee"])
    print("rapprochements de noms : %d membres distincts → %d entreprises" % (len(r), r["cik"].nunique()))
    print(paires.pivot_table(index="annee", columns="type", values="cik", aggfunc="size", fill_value=0).to_string())
    for t in ["client", "banque", "contrepartie", "partie_liee", "participation"]:
        x = paires[paires["type"] == t].groupby(["ticker_source", "ticker_cible"]).size().sort_values(ascending=False)
        print("--", t, ", ".join("%s→%s(%d)" % (a, b, n) for (a, b), n in x.head(25).items()))


if __name__ == "__main__":
    main()
