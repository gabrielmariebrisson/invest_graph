"""Évalue les options de construction du portefeuille et de combinaison des graines (ig/construction.py) sur les notes
DÉJÀ calculées du walk-forward 2013-2020 (resultats/verification/ablation_notes/<config>_g<k>.npz), sans réentraîner.

Critère écrit AVANT la lecture (11/12/2026) : une construction est préférée à « softmax » si, sur 2013-2020,
(1) l'IR résiduel factoriel (FF5 + Mom + BAB + QMJ) baisse de ≤ 0,15, ET (2) la concentration est au moins divisée par
deux (part moyenne de |rendement actif| venant des 3 premiers titres, ou poids actif maximal moyen). On ne choisit
PAS sur l'IR brut seul : le diagnostic factoriel montre que l'alpha vient de quelques titres, dont la répétition hors
échantillon n'est pas acquise (validation 2021-2022 consommée). Stress de coûts ×5 rapporté à part.

Usage : PANNEAU=<panneau des notes> python scripts/evaluer_construction.py [config=m_d32_lin50_sans_voisins]
Sortie : resultats/verification/construction_<config>.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.construction import RisqueActif, combiner, construire, indice_normalise  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402
from diagnostic_factoriel import facteurs, regresser  # noqa: E402

FIN = pd.Period("2020-12", "M")
OPTIONS = [("zscore", "softmax", {}), ("brut", "softmax", {}),
           ("zscore", "plafond", {"plafond": 0.02}), ("zscore", "plafond", {"plafond": 0.01}),
           ("zscore", "te", {"te_cible": 0.02}), ("zscore", "te", {"te_cible": 0.03}), ("zscore", "te", {"te_cible": 0.04}),
           ("brut", "te", {"te_cible": 0.03}), ("zscore", "te_plafond", {"te_cible": 0.03, "plafond": 0.02}),
           ("brut", "te_plafond", {"te_cible": 0.03, "plafond": 0.02})]


def main():
    from ig.donnees.panneau import Panneau
    cfg = charger_config()
    config = sys.argv[1] if len(sys.argv) > 1 else "m_d32_lin50_sans_voisins"
    p = Panneau(os.environ.get("PANNEAU"), sans=[], leger=True)
    fs = sorted(glob.glob(chemin("resultats", "verification", "ablation_notes", config + "_g*.npz")))
    zs = [np.load(f) for f in fs]
    mois_dec = [int(m) for m in zs[0]["mois"]]
    brut = np.full((len(zs), p.M, p.N), np.nan, np.float32)
    for g, z in enumerate(zs):
        brut[g, mois_dec] = z["notes"]
    notes = {mode: combiner(brut, p.dispo, mode)[0] for mode in ("zscore", "brut")}
    del brut
    F = facteurs()
    garder = [a for a in mois_dec if p.mois[a] + 1 <= FIN and periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"]
    risques = {}
    lignes = []
    for comb, mode, kw in OPTIONS:
        ser, ser5, w_prec, a_prec, actifs_max, top3, neff, rot = [], [], None, None, [], [], [], []
        for a in garder:
            d = p.dispo[a] & np.isfinite(p.ret[a]) & np.isfinite(notes[comb][a])
            if d.sum() < 50:
                continue
            if mode.startswith("te") and a not in risques:
                risques[a] = RisqueActif(p.ret, a, d)
            w = construire(notes[comb][a], p.w_idx[a], d, mode, risque=risques.get(a), **kw)
            wi = indice_normalise(p.w_idx[a], d)
            r = np.nan_to_num(p.ret[a])
            tr = 0.0 if (w_prec is None or a != a_prec + 1) else float((np.abs(w - w_prec) * p.spread[a]).sum())
            contrib = np.abs((w - wi) * r)
            ser.append((p.mois[a] + 1, float((w - wi) @ r - tr)))
            ser5.append(float((w - wi) @ r - 5 * tr))
            actifs_max.append(float((w - wi).max()))
            top3.append(float(np.sort(contrib)[-3:].sum() / max(contrib.sum(), 1e-12)))
            neff.append(1 / float((w ** 2).sum()))
            rot.append(float(np.abs(w - w_prec).sum()) if (w_prec is not None and a == a_prec + 1) else np.nan)
            w_prec, a_prec = w, a
        s = pd.Series(dict(ser))
        assert s.index.max() <= FIN
        x = s.to_frame("e").join(F, how="inner")
        reg = regresser(x["e"].values, x[F.columns])
        e5 = np.array(ser5)
        lignes.append({"combinaison": comb, "mode": mode, **{k: v for k, v in kw.items()}, "mois": len(s),
                       "excedent_an": s.mean() * 12, "ir": s.mean() / s.std() * np.sqrt(12),
                       "ir_residuel": reg["ir_residuel"], "alpha_an": reg["alpha_an"], "r2_fact": reg["r2"],
                       "ir_couts_x5": e5.mean() / e5.std() * np.sqrt(12), "poids_actif_max": np.mean(actifs_max),
                       "part_top3": np.mean(top3), "n_eff": np.mean(neff), "rotation_mois": np.nanmean(rot)})
        print(pd.DataFrame(lignes[-1:]).round(4).to_string(index=False, header=len(lignes) == 1), flush=True)
    t = pd.DataFrame(lignes)
    t.to_csv(chemin("resultats", "verification", "construction_%s.csv" % config), index=False)


if __name__ == "__main__":
    main()
