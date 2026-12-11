"""Chiffres du PDF des données manquantes (scripts/rapport_donnees_manquantes.py) → donnees/derive/stats_manquants.json.
Déplacé du bloc-notes le 30/11/2026 : l'ancien script de nuit appelait le rapport sans ce fichier (échec silencieux)."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from exporter_explorateur import groupe_colonne, noms_societes, joli_nom
from ig.donnees.unites import unite
m = json.load(open("donnees/derive/panneau_meta.json")); z = np.load("donnees/derive/panneau.npz")
Xb = np.load("donnees/derive/panneau_brut.npz")["Xb"]; D = z["dispo"].astype(bool); mois = m["mois"]; cols = m["colonnes"]; t = m["tickers"]
P = [("2009-01", "2010-05"), ("2010-06", "2014-12"), ("2015-01", "2019-12"), ("2020-01", "2022-12"), ("2023-01", "2023-12")]
idx = [a for a, mo in enumerate(mois) if "2009-01" <= mo <= "2023-12"]
doc = pd.read_csv("donnees/brut/osap/SignalDoc.csv"); dosap = dict(zip(doc["Acronym"], doc["LongDescription"].fillna("").astype(str)))
flags = {c for c in cols if c.startswith("a_") or c == "ebitda_negatif"}
out = {}
ab = pd.read_csv("donnees/derive/absences_membres.csv"); ab = ab[(ab.mois >= "2009-01") & (ab.mois <= "2023-12")]
ab["c"] = ab.cause.str.split(":").str[0]
out["absences"] = {"dispo": int(D[idx].sum()), "absents": len(ab), "causes": ab.c.value_counts().to_dict(),
    "par_periode": [{"p": "%s → %s" % p, "dispo": int(D[[a for a, mo in enumerate(mois) if p[0] <= mo <= p[1]]].sum()),
                     "abs": int(((ab.mois >= p[0]) & (ab.mois <= p[1])).sum()),
                     "causes": ab[(ab.mois >= p[0]) & (ab.mois <= p[1])].c.value_counts().to_dict()} for p in P]}
noms = noms_societes(np.array(t + sorted(set("T:" + s for s in ab.symbole))))
top = ab[ab.c == "aucune_serie_de_cours"].groupby("symbole").mois.agg(["min", "max", "count"]).sort_values("count", ascending=False).head(30)
out["top_sans_cours"] = [{"s": s, "nom": joli_nom(noms.get("T:" + s, noms.get(s, s))), "de": r["min"], "a": r["max"], "n": int(r["count"])} for s, r in top.iterrows()]
oth = ab[ab.c.isin(["capitalisation_impossible", "pas_de_cik", "cours_pas_encore_valide", "cours_manquant_a_la_decision"])].groupby(["c", "symbole"]).size().sort_values(ascending=False).head(20)
out["top_autres"] = [{"c": c, "s": s, "n": int(n)} for (c, s), n in oth.items()]
# attributs
rows = []
for j, c in enumerate(cols):
    if c in flags: continue
    v = np.concatenate([Xb[a][D[a]][:, j] for a in idx])
    parp = []
    for p in P:
        ii = [a for a, mo in enumerate(mois) if p[0] <= mo <= p[1]]
        parp.append(round(100 * (1 - np.isfinite(np.concatenate([Xb[a][D[a]][:, j] for a in ii])).mean()), 1))
    premier = next((mois[a] for a in idx if np.isfinite(Xb[a][D[a]][:, j]).mean() > 0.05), None)
    rows.append({"c": c, "fam": groupe_colonne(c), "vide": round(100 * (1 - np.isfinite(v).mean()), 1), "per": parp,
                 "premier": premier, "def": unite(c, dosap)[1][:90]})
out["attributs"] = rows
fam = pd.DataFrame(rows).groupby("fam").agg(n=("c", "size"), vide=("vide", "mean")).sort_values("vide", ascending=False)
out["familles"] = [{"fam": f, "n": int(r.n), "vide": round(r.vide, 1)} for f, r in fam.iterrows()]
# liens
V = z["voisins"]; rl = []
for q, r in enumerate(m["relations"]):
    rl.append({"r": r, "per": [round(100 * np.mean(np.concatenate([(V[a][D[a]][:, q, 0] >= 0) for a in [a for a, mo in enumerate(mois) if p[0] <= mo <= p[1]]])), 0) for p in P]})
out["liens"] = rl
# annexes
an = []
for k in ["etat", "banque", "region", "fonds", "facteur", "theme", "secteur"]:
    W = z["W_" + k]
    an.append({"k": k, "per": [round(100 * np.mean(np.concatenate([(np.abs(W[a][D[a]]).sum(1) > 0) for a in [a for a, mo in enumerate(mois) if p[0] <= mo <= p[1]]])), 0) for p in P]})
out["annexes"] = an
X = np.concatenate([Xb[a][D[a]][:, [j for j, c in enumerate(cols) if c not in flags]] for a in idx])
out["global_attr_vide"] = round(100 * (1 - np.isfinite(X).mean()), 1)
out["n_attr"] = len(cols); out["n_mois"] = len(idx)
json.dump(out, open("donnees/derive/stats_manquants.json", "w"), ensure_ascii=False, default=str)
print("ok", out["global_attr_vide"], len(rows))
print(out["familles"])
print(out["liens"]); print(out["annexes"])
