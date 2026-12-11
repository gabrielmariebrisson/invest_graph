"""Reconstruit resultats/verification/ablation_sources_graines.csv et ablation_sources.csv à partir des notes brutes
de chaque graine (resultats/verification/ablation_notes/<variante>_g<k>.npz), avec la même mesure que l'ablation
(ablation_sources.mesurer : softmax(log w_idx + note), excédent net du spread × rotation sur le réplicat, IC de rang).
11/12/2026 : les deux CSV avaient été écrasés par une relance partielle. Les variantes « _p2 » (panneau corrigé du
11/12) sont mesurées sur le panneau courant, les autres sur PANNEAU_ANCIEN (celui de leurs notes). Mois de rendement
≤ 2020-12 seulement (assert).

Usage : PANNEAU_ANCIEN=donnees/derive/sauvegarde_20261211_avant_flottant/panneau.npz python scripts/resumer_ablation_notes.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ablation_sources import VARIANTES, mesurer  # noqa: E402

FIN = pd.Period("2020-12", "M")


def main():
    from ig.donnees.panneau import Panneau
    fs = sorted(glob.glob(chemin("resultats", "verification", "ablation_notes", "*_g*.npz")))
    par = {}
    for f in fs:
        m = re.match(r"(.+)_g(\d+)\.npz$", os.path.basename(f))
        par.setdefault(m.group(1), []).append((int(m.group(2)), f))
    panneaux = {}
    lignes = []
    for nom, gs in sorted(par.items()):
        chemin_p = None if nom.endswith("_p2") else os.environ.get("PANNEAU_ANCIEN")
        sans = tuple(sorted(VARIANTES.get(nom, [])))
        cle = (chemin_p, sans)
        if cle not in panneaux:
            panneaux.clear()
            panneaux[cle] = Panneau(chemin_p, sans=list(sans), leger=True)
        p = panneaux[cle]
        for g, f in sorted(gs):
            z = np.load(f)
            mois = [int(x) for x in z["mois"]]
            assert max(p.mois[a] + 1 for a in mois) <= FIN, nom
            e, ic = mesurer(p, mois, z["notes"])
            lignes.append({"variante": nom, "graine": g, "excedent_an": 12 * e.mean(),
                           "ir": e.mean() / (e.std() + 1e-12) * np.sqrt(12), "ic": float(np.nanmean(ic)),
                           "panneau": "corrige_11_12" if chemin_p is None else "avant_flottant"})
        print("%-30s %2d graines" % (nom, len(gs)), flush=True)
    d = pd.DataFrame(lignes)
    d.to_csv(chemin("resultats", "verification", "ablation_sources_graines.csv"), index=False)
    t = d.groupby("variante").agg(excedent_an=("excedent_an", "mean"), excedent_sd=("excedent_an", "std"),
                                  ir=("ir", "mean"), ir_sd=("ir", "std"), ic=("ic", "mean"),
                                  graines=("graine", "size"), panneau=("panneau", "first"))
    t.to_csv(chemin("resultats", "verification", "ablation_sources.csv"))
    print(t.round(4).to_string())


if __name__ == "__main__":
    main()
