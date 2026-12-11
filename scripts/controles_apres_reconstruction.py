"""Barrière automatique avant l'entraînement (nuit du 29 au 30/11/2026, sans Claude ni internet après 8 h).

Vérifie sur le panneau reconstruit que chaque correction de la nuit a pris effet, et que le verrou du test tient.
Code de sortie 0 = tout passe (l'orchestrateur lance alors les entraînements) ; 1 = au moins un échec (rien n'est
entraîné). Résultat détaillé : resultats/verification/controles_apres_reconstruction.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

m = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
z = np.load(chemin("donnees", "derive", "panneau.npz"))
Xb = np.load(chemin("donnees", "derive", "panneau_brut.npz"))["Xb"]
cols, mois, t = m["colonnes"], m["mois"], m["tickers"]
D, cap = z["dispo"].astype(bool), z["cap_firme"]
res = []


def ok(nom, cond, detail=""):
    res.append({"controle": nom, "ok": bool(cond), "detail": str(detail)})
    print(("OK    " if cond else "ÉCHEC ") + nom + ("  (" + str(detail) + ")" if detail else ""), flush=True)


def val(cle, mo, col):
    if cle not in t or col not in cols:
        return np.nan
    a, i = mois.index(mo), t.index(cle)
    return float(Xb[a, i, cols.index(col)])


def rev(cle, mo):
    a, i = mois.index(mo), t.index(cle)
    return val(cle, mo, "sp") * float(cap[a, i])


# 1. verrou du test : aucun rendement de 2023 et après
fin_val = mois.index("2022-11")
ok("verrou du test (aucun rendement de décision ≥ 2022-12)", not np.isfinite(z["ret"][fin_val + 1:]).any(),
   "%d valeurs" % int(np.isfinite(z["ret"][fin_val + 1:]).sum()))
# 2. DuPont = E. I. du Pont (CA ~ 25-35 Md$ en 2014), plus DuPont Fabros (~0,4 Md$)
k = "K:DD-201708"
r = rev(k, "2014-06") if k in t else np.nan
ok("DuPont 2014 : CA d'E. I. du Pont", 15e9 < r < 45e9, "%.1f Md$" % (r / 1e9))
# 3. Baker Hughes : comptes 2009-2017
k = "BKR" if "BKR" in t else "BHGE"
r = rev(k, "2014-06") if k in t else np.nan
ok("Baker Hughes 2014 : CA présent", 10e9 < r < 40e9, "%s %.1f Md$" % (k, r / 1e9))
# 4. General Mills : CA sans saut
i = t.index("GIS")
rv = Xb[:, i, cols.index("sp")] * cap[:, i]
a0 = mois.index("2012-01")
q = rv[a0 + 1:] / rv[a0:-1]
q = q[np.isfinite(q)]
ok("General Mills : CA 12 mois sans saut > ×2", ((q > 2) | (q < 0.5)).sum() == 0, "%d sauts" % int(((q > 2) | (q < 0.5)).sum()))
# 5. sauts de CA dans tout le panneau : en baisse nette (avant : 100)
rev_all = Xb[:, :, cols.index("sp")] * cap
n = 0
for a in range(mois.index("2010-06"), mois.index("2022-11")):
    okm = D[a] & D[a + 1] & np.isfinite(rev_all[a]) & np.isfinite(rev_all[a + 1]) & (rev_all[a] > 0)
    qq = rev_all[a + 1, okm] / rev_all[a, okm]
    n += int(((qq > 2) | (qq < 0.5)).sum())
ok("sauts de CA > ×2 dans le panneau ≤ 50 (100 avant correction)", n <= 50, "%d" % n)
# 6. WestRock 2017 : capitalisation
k = next((x for x in ("WRK", "F:WRK", "T:WRK", "K:WRK") if x in t), "WRK")
a = mois.index("2017-06")
ok("WestRock 2017 : membre avec capitalisation", k in t and D[a, t.index(k)] and np.isfinite(cap[a, t.index(k)]),
   "%.1f Md$" % (cap[a, t.index(k)] / 1e9) if k in t else "absent")
# 7. 21st Century Fox 2013-2018
k = next((x for x in t if "TFCFA" in x), "TFCFA-201903")
nb = int(D[mois.index("2013-07"):mois.index("2018-02"), t.index(k)].sum()) if k in t else 0
ok("21st Century Fox membre 2013-2018", nb >= 40, "%d mois" % nb)
# 8. effectifs de Regeneron 2012 (exercice 2012 → décisions 2013)
e = pd.read_parquet(chemin("donnees", "derive", "effectifs_10k.parquet"))
x = e[(e["cik"] == 872589) & (e["annee"] == 2012)]
ok("Regeneron : effectifs 2012", len(x) == 1 and 1500 < float(x["effectifs"].iloc[0]) < 2500,
   x["effectifs"].tolist())
# 9. liens du texte intégrés (D1 / E14)
p = chemin("donnees", "derive", "clients_texte.parquet")
nl = int(pd.read_parquet(p)["relation"].notna().sum()) if os.path.exists(p) else 0
ok("liens clients / fournisseurs du texte (D1) ≥ 1 000", nl >= 1000, nl)
# 10. contrats : relus par Fino1 v3 (colonne « partie »)
f = pd.read_parquet(chemin("donnees", "derive", "fino1_contrats.parquet"))
ok("contrats relus (Fino1 v3, partie confirmée)", "partie" in f and f["partie"].sum() > 100,
   int(f["partie"].sum()) if "partie" in f else "colonne absente")
# 11. Lazy Prices réintégré (colonnes présentes et non vides en 2015)
lp = [c for c in cols if c.startswith("similarite_10k") or c == "variation_longueur_10k"]
a = mois.index("2015-06")
ok("Lazy Prices présent", bool(lp) and np.isfinite(Xb[a, D[a], cols.index(lp[0])]).mean() > 0.5, lp[:2])
# 12. taille du panneau cohérente
ok("panneau : ≥ 330 mois, ≥ 900 entités", len(mois) >= 330 and len(t) >= 900, "%d × %d" % (len(mois), len(t)))
# 13. (ajout du 30/11, 21 h) toutes les entrées lues par le modèle sont finies : W_etat contenait 25 476 NaN (somme de
# séries mal alignées) → poids du scoreur et du PPO NaN dès le premier pas, entraînement de 19 h 17 inutilisable
lus = ["X", "w_idx", "spread", "poids_v", "attr_v"] + [k for k in z.files if k[:2] in ("Z_", "W_")]
def non_finis(k):
    """Par tranches de 24 mois : pas de copie float32 entière de X / poids_v / attr_v (0,8 à 1,3 Go, relecture 30/11)."""
    x = z[k]
    return int(sum((~np.isfinite(x[i:i + 24])).sum() for i in range(0, x.shape[0], 24)))


mauvais = {k: non_finis(k) for k in lus if k in z.files}
mauvais = {k: v for k, v in mauvais.items() if v}
ok("entrées du modèle toutes finies (X, poids, nœuds annexes)", not mauvais, mauvais or "")
# 14. banc d'essai à une époque (verification_une_epoque.py, lancé par chaine_reconstruction.sh) : notes finies, sur CE panneau
sv = chemin("donnees", "derive", "scores_verif.npz")
recent = os.path.exists(sv) and os.path.getmtime(sv) > os.path.getmtime(chemin("donnees", "derive", "panneau.npz"))
nf = int(np.isfinite(np.load(sv)["note"]).sum()) if recent else 0
ok("banc d'essai 1 époque : notes finies sur le panneau courant", recent and nf > 10000,
   "%d notes finies%s" % (nf, "" if recent else " (fichier plus ancien que le panneau)"))

json.dump(res, open(chemin("resultats", "verification", "controles_apres_reconstruction.json"), "w"),
          ensure_ascii=False, indent=1)
sys.exit(0 if all(r_["ok"] for r_ in res) else 1)
