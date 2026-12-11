"""Fichier de notes d'un scoreur À PARTIR DE L'ABLATION, sans refaire le walk-forward (10/12/2026 : l'entraînement final
refaisait le même calcul que l'ablation pour 2013-2020).

Réunit, graine par graine : les notes walk-forward des mois d'entraînement (resultats/verification/ablation_notes,
dossiers rapatriés du cloud compris) et les notes SCELLÉES de la validation (ablation_notes_scellees : le dernier
modèle de la graine, entraîné sur des mois ≤ entrainement_fin, note la validation sans rien en apprendre). Combine
comme le walk-forward officiel (scoreur.agreger : note = moyenne des z-scores, σ = dispersion entre graines) et écrit
donnees/derive/scores_<variante>_ablation.npz (brut, note, sigma, sans), lisible par le PPO et l'évaluation :
SCORES=scores_<variante>_ablation. Aucun mois de test (l'ablation ne les note pas).

Différence avec scripts/entrainer_final.py : l'ablation peut réentraîner tous les ABLATION_PAS mois (1 = chaque mois,
comme l'entraînement final) ; les numéros de graine diffèrent (10 000 + g contre g × 1000 + k).

Usage : python scripts/assembler_scores.py <variante>
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from ig.scoreur import agreger  # noqa: E402
from ablation_sources import VARIANTES  # noqa: E402
from tableau_final import fichiers_notes  # noqa: E402


def scellees(nom):
    out = {}
    for f in glob.glob(chemin("resultats", "verification", "ablation_notes_scellees", nom + "_g*.npz")) + \
            glob.glob(chemin("resultats", "verification", "cloud_*", "ablation_notes_scellees", nom + "_g*.npz")):
        g = re.search(r"/%s_g(\d+)\.npz$" % re.escape(nom), f)
        if g and (int(g.group(1)) not in out or os.path.getmtime(f) > os.path.getmtime(out[int(g.group(1))])):
            out[int(g.group(1))] = f
    return out


def main():
    from ig.donnees.panneau import Panneau
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    nom = sys.argv[1]
    cfg = charger_config()
    sans = sorted(set(cfg.get("entrainement_variantes", {}).get("sources_exclues") or []) | set(VARIANTES.get(nom, [])))
    p = Panneau(sans=sans, leger=True)
    ent, sce = fichiers_notes(nom), scellees(nom)
    graines = sorted(set(ent) & set(sce))
    if not graines:
        raise SystemExit("%s : aucune graine avec notes d'entraînement ET notes scellées" % nom)
    if set(ent) != set(sce):
        print("attention : graines sans notes scellées ignorées : %s" % sorted(set(ent) ^ set(sce)))
    brut = np.full((len(graines), p.M, p.N), np.nan, np.float32)
    for i, g in enumerate(graines):
        a, b = np.load(ent[g]), np.load(sce[g])
        assert not set(a["mois"]) & set(b["mois"]), "mois communs entre entraînement et validation"
        brut[i, a["mois"]] = a["notes"]
        brut[i, b["mois"]] = b["notes"]
    note, sigma = agreger(brut, p.dispo)
    f = chemin("donnees", "derive", "scores_%s_ablation.npz" % nom)
    np.savez_compressed(f, brut=brut, note=note, sigma=sigma, sans=np.array(sans, dtype="U64"))
    print("écrit : %s (%d graines ; mois notés : %d) — PPO : SCORES=scores_%s_ablation" % (
        f, len(graines), int(np.isfinite(note).any(1).sum()), nom))


if __name__ == "__main__":
    main()
