"""Évaluation du prédicteur complet (scores.npz, walk-forward mensuel hors échantillon, gel 2020-12) contre le S&P 500.

Même règle que scripts/evaluation_walk_forward.py : w = softmax(log w_indice + note), net du spread × rotation, contre
l'indice ; par graine (z-score en coupe) et pour la note moyenne. Périodes : entraînement hors échantillon, stress,
validation (2021-2022). La période de test n'est jamais lue (rendements absents du panneau, ig/periodes.py).
Sorties : resultats/verification/evaluation_walk_forward.csv et _mois.csv (variante « predicteur »), lues par
l'explorateur (vue Performance).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees.panneau import Panneau  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402
from evaluation_walk_forward import resumer  # noqa: E402


def sortie():
    """Dossier des résultats : resultats/verification pour le scoreur par défaut, resultats/verification/final_<SCORES>
    pour un scoreur choisi (évite que les 3 scoreurs finaux s'écrasent)."""
    nom = os.environ.get("SCORES", "scores")
    d = chemin("resultats", "verification") if nom == "scores" else chemin("resultats", "verification", "final_" + nom)
    os.makedirs(d, exist_ok=True)
    return d


def serie(p, notes, nom, graine, cfg):
    lignes, w_prec, b_prec = [], None, None
    for b in range(p.M):
        s = notes[b]
        d = p.dispo[b] & np.isfinite(p.ret[b]) & np.isfinite(s)
        if d.sum() < 50 or not np.isfinite(p.bench[b]):
            continue
        lg = np.where(d, np.log(np.maximum(p.w_idx[b], 1e-12)) + np.nan_to_num(s), -np.inf)
        w = np.exp(lg - lg.max())
        w /= w.sum()
        wi = np.where(d, p.w_idx[b], 0.0)
        wi /= wi.sum()
        r = np.nan_to_num(p.ret[b])
        frais = 0.0 if (w_prec is None or b != b_prec + 1) else float((np.abs(w - w_prec) * p.spread[b]).sum())
        ic = pd.Series(s[d]).corr(pd.Series(p.ret[b][d]), method="spearman")
        lignes.append({"variante": nom, "graine": graine, "mois": str(p.mois[b] + 1),
                       "periode": periode_du_mois(p.mois[b] + 1, cfg), "excedent": float(w @ r - wi @ r - frais),
                       "ic": ic})
        w_prec, b_prec = w, b
    return lignes


def main():
    cfg = charger_config()
    # scoreur choisi (10/12/2026) : SCORES = nom du fichier de notes (scores_<variante> d'entrainer_final.py, défaut
    # « scores ») ; SOURCES_SANS = sources retirées par cette variante (même panneau que le scoreur)
    z = np.load(chemin("donnees", "derive", os.environ.get("SCORES", "scores") + ".npz"))
    # sources retirées : celles ENREGISTRÉES avec les notes (même panneau que le scoreur), sinon SOURCES_SANS
    enreg = [str(x) for x in z["sans"]] if "sans" in z.files else []
    sans_ = sorted(set((cfg.get("entrainement_variantes", {}).get("sources_exclues") or []) + enreg + [
        x for x in os.environ.get("SOURCES_SANS", "").split(",") if x]))
    p = Panneau(os.environ.get("PANNEAU"), sans=sans_)
    brut, note = z["brut"], z["note"]
    lignes = []
    for g in range(brut.shape[0]):
        zg = np.full_like(brut[g], np.nan)
        for a in range(p.M):
            ok = p.dispo[a] & np.isfinite(brut[g, a])
            if ok.sum() > 2:
                v = brut[g, a, ok]
                zg[a, ok] = (v - v.mean()) / max(v.std(), 1e-9)
        lignes += serie(p, zg, "predicteur", g, cfg)
    lignes += serie(p, note, "predicteur_moyenne", -1, cfg)
    d = pd.DataFrame(lignes)
    d.to_csv(os.path.join(sortie(), "evaluation_walk_forward_mois.csv"), index=False)
    r = resumer(d)
    r.to_csv(os.path.join(sortie(), "evaluation_walk_forward.csv"), index=False)
    print(r.groupby(["variante", "periode"])[["mois", "excedent_an", "ir", "ic", "t_ic"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
