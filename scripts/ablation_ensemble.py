"""Combinaison des graines et contrôle négatif, à partir des notes enregistrées par scripts/ablation_sources.py
(resultats/verification/ablation_notes/<variante>_g<graine>.npz) : aucun réentraînement.

Pistes de l'architecte et du chercheur d'état de l'art du 09/12/2026 :
- A. combinaison des graines : notes standardisées en coupe par graine puis moyennées (scoreur.agreger, comme le
  walk-forward final, DEC-46), mesurées comme une seule note ; comparées à chaque graine seule, standardisée de même ;
- B. contrôle négatif : notes de chaque graine MÉLANGÉES entre titres disponibles chaque mois (20 tirages) → l'IC et
  l'IR que donne le hasard seul, pour savoir si un écart d'IC (0,005 contre 0,011) dépasse le bruit.
Mêmes mois (entraînement ≤ 2020-12, hors stress), même portefeuille, mêmes frais que l'ablation.

Usage : [ABLATION_KAPPAS=0.5,1,2] python scripts/ablation_ensemble.py variante[,variante…]
Sortie : resultats/verification/ablation_ensemble.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from ig.scoreur import agreger  # noqa: E402
from ablation_sources import REGLAGES, VARIANTES, mesurer  # noqa: E402


def resume(e, ic):
    return {"excedent_an": e.mean() * 12, "ir": e.mean() / (e.std() + 1e-12) * np.sqrt(12), "ic": float(np.nanmean(ic))}


def main():
    from ig.donnees.panneau import Panneau
    cfg = charger_config()
    exclues = list(cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
    rng = np.random.default_rng(0)
    lignes = []
    for nom in sys.argv[1].split(","):
        fichiers = sorted(glob.glob(chemin("resultats", "verification", "ablation_notes", nom + "_g*.npz")))
        if not fichiers:
            print("%s : aucune note enregistrée" % nom)
            continue
        p = Panneau(sans=sorted(set(exclues) | set(VARIANTES[nom])), leger=True)
        kappa = REGLAGES.get(nom, {}).get("portefeuille_kappa")
        z = [np.load(f) for f in fichiers]
        mois = z[0]["mois"]
        assert all(np.array_equal(x["mois"], mois) for x in z), "graines sur des mois différents"
        brut = np.full((len(z), p.M, p.N), np.nan, np.float32)
        for g, x in enumerate(z):
            brut[g, mois] = x["notes"]
        note, _ = agreger(brut, p.dispo)
        # chaque graine seule, standardisée comme dans la combinaison (comparaison à armes égales)
        for g in range(len(z)):
            ng, _ = agreger(brut[g:g + 1], p.dispo)
            lignes.append({"variante": nom, "mesure": "graine %d (standardisée)" % g, **resume(*mesurer(p, mois, ng[mois], kappa))})
        lignes.append({"variante": nom, "mesure": "COMBINÉE (%d graines)" % len(z), **resume(*mesurer(p, mois, note[mois], kappa))})
        # portefeuille ADDITIF borné sur les MÊMES notes (aucun réentraînement) : κ de ABLATION_KAPPAS
        for k_ in [float(x) for x in os.environ.get("ABLATION_KAPPAS", "").split(",") if x]:
            lignes.append({"variante": nom, "mesure": "COMBINÉE, portefeuille additif κ=%g" % k_,
                           **resume(*mesurer(p, mois, note[mois], k_))})
        # contrôle négatif : notes mélangées entre titres disponibles, chaque mois
        hasard = []
        for _ in range(20):
            nm = note[mois].copy()
            for k, a in enumerate(mois):
                d = np.where(p.dispo[a] & np.isfinite(nm[k]))[0]
                nm[k, d] = nm[k, rng.permutation(d)]
            hasard.append(resume(*mesurer(p, mois, nm, kappa)))
        h = pd.DataFrame(hasard)
        lignes.append({"variante": nom, "mesure": "HASARD (20 mélanges) moyenne", **h.mean().to_dict()})
        lignes.append({"variante": nom, "mesure": "HASARD (20 mélanges) écart-type", **h.std().to_dict()})
        del p
    t = pd.DataFrame(lignes)
    t.to_csv(chemin("resultats", "verification", "ablation_ensemble.csv"), index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
