"""Écart de poids (pts) par année des principaux paris (scoreur seul, m = 1), mois d'entraînement 2013-2020 seulement."""
import json
import sys

import numpy as np
import pandas as pd

R = "/Users/gabrielmariebrisson/Documents/invest_graphe"
sys.path.insert(0, R)
from ig import charger_config  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402

cfg = charger_config()
S = R + "/donnees/derive/sauvegarde_20261211_avant_flottant/"
meta = json.load(open(S + "panneau_meta.json"))
z = np.load(S + "panneau.npz")
dispo, w_idx = z["dispo"], z["w_idx"]
mois = pd.PeriodIndex(meta["mois"], freq="M")
TK = list(meta["tickers"])
T = ["AAPL", "MSFT", "XOM", "BRK-B", "HD", "DIS", "GOOGL", "AMZN", "T", "JNJ"]
out = []
for k, f in {"GNN": "scores_m_gnn_d32_lin50", "L": "scores_m_d32_lin50_sans_voisins", "S": "scores_m_d32_sans_voisins"}.items():
    note = np.load(R + "/donnees/derive/%s.npz" % f)["note"]
    MO = [a for a in range(len(mois)) if periode_du_mois(mois[a] + 1, cfg) == "entrainement"
          and np.isfinite(note[a][dispo[a]]).any()]
    assert max(mois[a] + 1 for a in MO) <= pd.Period("2020-12", "M")
    for a in MO:
        d = dispo[a]
        wi = np.where(d, w_idx[a], 0.0)
        wi = wi / wi.sum()
        lg = np.where(d, np.log(np.maximum(w_idx[a], 1e-12)) + np.nan_to_num(note[a]), -np.inf)
        w = np.exp(lg - lg.max())
        w /= w.sum()
        for t in T:
            j = TK.index(t)
            out.append({"scoreur": k, "an": mois[a].year, "titre": t, "ecart_pts": 100 * (w[j] - wi[j]),
                        "poids_indice_pct": 100 * wi[j], "note": float(note[a][j]) if d[j] else np.nan})
o = pd.DataFrame(out)
o.to_csv(R + "/resultats/verification/rapport_20261211/03m_grands_paris_par_annee.csv", index=False)
print(o.pivot_table(index=["scoreur", "titre"], columns="an", values="ecart_pts").round(2).to_string())
