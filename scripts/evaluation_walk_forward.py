"""Évaluation hors échantillon sur le walk-forward (DEC-94) : plus de puissance que les 24 mois de validation seuls.

Chaque mois de décision est noté par un modèle entraîné sur le SEUL passé (fenêtre de 60 mois de rendement
d'entraînement ≤ ce mois, hors stress) ; réentraînement tous les `pas` mois en repartant du modèle précédent
(démarrage à chaud), gel après entrainement_fin (aucun mois de validation ni de test dans un entraînement).
Mesuré : portefeuille w = softmax(log w_indice + note) contre l'indice, net du spread × rotation, sur
  - « hors échantillon entraînement » : mois de rendement ≤ entrainement_fin hors stress, prédits sans les avoir vus ;
  - « validation » : 2021-01 → 2022-12.
Le stress (2020-02 → 2020-06) est rapporté à part ; la période de test n'est jamais lue (ig/periodes.py).
Sortie : resultats/verification/evaluation_walk_forward.csv (par variante et par graine) et _mois.csv (série).

Usage : python scripts/evaluation_walk_forward.py [graines=2] [variantes=complet,sans_tous_ajouts] [pas=12]
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ablation_sources import VARIANTES, REGLAGES, MODELES  # noqa: E402


def _tache(args):
    nom, graine, pas = args
    import torch
    torch.set_num_threads(3)
    from ig import scoreur
    from ig.donnees.panneau import Panneau
    from ig.periodes import periode_du_mois, mois
    cfg = charger_config()
    cfg["scoreur"].update(REGLAGES.get(nom, {}))
    S = cfg["scoreur"]
    exclues = list(cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
    # PANNEAU : copie figée (une reconstruction pendant l'évaluation ne doit pas changer les données en cours de route)
    p = Panneau(os.environ.get("PANNEAU"), sans=sorted(set(exclues) | set(VARIANTES[nom])), leger=True)
    p.voisins = p.voisins.astype(np.int16)
    p.poids_v = p.poids_v.astype(np.float16)
    gel = mois(S["geler_apres"])
    lisibles = [a for a in range(p.M - 1) if np.isfinite(p.bench[a])]
    cand = [a for a in lisibles if len(scoreur.mois_entrainement(p, a, cfg)) >= int(S["fenetre_min_mois"])]
    reent = [a for a in cand if p.mois[a] <= gel][::pas]
    a_gel = max(a for a in cand if p.mois[a] <= gel)
    if reent[-1] != a_gel:
        reent.append(a_gel)
    t0 = time.time()
    notes = {}
    modele = None
    for k, a in enumerate(reent):
        idx = scoreur.mois_entrainement(p, a, cfg)
        modele = scoreur.entrainer(p, idx, 20_000 + 100 * graine + k, cfg, variante=MODELES.get(nom), modele=modele,
                                   epoques=None if k == 0 else 2 * int(S.get("epoques_suite", 30)))
        fin = reent[k + 1] if k + 1 < len(reent) else (lisibles[-1] + 1)
        cibles = [b for b in lisibles if a <= b < fin]
        for b, s in zip(cibles, scoreur.predire(modele, p, cibles)):
            notes[b] = s
    lignes = []
    w_prec, b_prec = None, None
    for b in sorted(notes):
        per = periode_du_mois(p.mois[b] + 1, cfg)
        d = p.dispo[b] & np.isfinite(p.ret[b])
        lg = np.where(d, np.log(np.maximum(p.w_idx[b], 1e-12)) + notes[b], -np.inf)
        w = np.exp(lg - lg.max())
        w /= w.sum()
        wi = np.where(d, p.w_idx[b], 0.0)
        wi /= wi.sum()
        r = np.nan_to_num(p.ret[b])
        frais = 0.0 if (w_prec is None or b != b_prec + 1) else float((np.abs(w - w_prec) * p.spread[b]).sum())
        ic = pd.Series(notes[b][d]).corr(pd.Series(p.ret[b][d]), method="spearman")
        lignes.append({"variante": nom, "graine": graine, "mois": str(p.mois[b] + 1), "periode": per,
                       "excedent": float(w @ r - wi @ r - frais), "ic": ic})
        w_prec, b_prec = w, b
    return lignes, time.time() - t0


def resumer(d):
    out = []
    for (v, g, per), x in d.groupby(["variante", "graine", "periode"]):
        e = x["excedent"].values
        out.append({"variante": v, "graine": g, "periode": per, "mois": len(e), "excedent_an": e.mean() * 12,
                    "ir": e.mean() / (e.std() + 1e-12) * np.sqrt(12), "ic": x["ic"].mean(),
                    "t_ic": x["ic"].mean() / (x["ic"].std() + 1e-12) * np.sqrt(len(x))})
    return pd.DataFrame(out)


def main():
    graines = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    noms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["complet", "sans_tous_ajouts"]
    pas = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    taches = [(n, g, pas) for n in noms for g in range(graines)]
    tout = []
    with ProcessPoolExecutor(int(os.environ.get("ABLATION_PROCESSUS", 2))) as ex:
        for lignes, sec in ex.map(_tache, taches):
            tout.extend(lignes)
            r = resumer(pd.DataFrame(lignes))
            print("%s graine %d (%.0f s) :" % (lignes[0]["variante"], lignes[0]["graine"], sec), flush=True)
            print(r.round(4).to_string(index=False), flush=True)
    d = pd.DataFrame(tout)
    d.to_csv(chemin("resultats", "verification", "evaluation_walk_forward_mois.csv"), index=False)
    r = resumer(d)
    r.to_csv(chemin("resultats", "verification", "evaluation_walk_forward.csv"), index=False)
    print("\n" + r.groupby(["variante", "periode"])[["mois", "excedent_an", "ir", "ic", "t_ic"]].mean().round(4)
          .to_string())


if __name__ == "__main__":
    main()
