"""Entraînement du RL gestionnaire (PPO, politique à encodeur GNN, ig/politique.py) sur les notes du prédicteur.

Décision de l'utilisateur du 29/11/2026 : après le prédicteur, entraîner le GNN DU PPO. Départs et chaînes sur les
seuls mois d'entraînement (ig/ppo.departs_possibles) ; puis déroulé déterministe sur la validation (décisions
2020-12 → 2022-11, rendements 2021-01 → 2022-12). Test jamais lu.
Usage : python scripts/entrainer_ppo.py [graines=3] [processus=3]
Sorties : resultats/verification/ppo_graine{g}.pt, ppo_hist_graine{g}.json, ppo_validation.csv
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402


def sortie():
    """Dossier des résultats : resultats/verification pour le scoreur par défaut, resultats/verification/final_<SCORES>
    pour un scoreur choisi (évite que les 3 scoreurs finaux s'écrasent)."""
    nom = os.environ.get("SCORES", "scores")
    d = chemin("resultats", "verification") if nom == "scores" else chemin("resultats", "verification", "final_" + nom)
    os.makedirs(d, exist_ok=True)
    return d


def _tache(g):
    import torch
    torch.set_num_threads(2)
    from ig import ppo
    from ig.donnees.panneau import Panneau
    cfg = charger_config()
    # scoreur choisi (10/12/2026) : SCORES = nom du fichier de notes (scores_<variante> d'entrainer_final.py, défaut
    # « scores ») ; SOURCES_SANS = sources retirées par cette variante (même panneau que le scoreur)
    z = np.load(chemin("donnees", "derive", os.environ.get("SCORES", "scores") + ".npz"))
    # sources retirées : celles ENREGISTRÉES avec les notes (même panneau que le scoreur), sinon SOURCES_SANS
    enreg = [str(x) for x in z["sans"]] if "sans" in z.files else []
    sans_ = sorted(set((cfg.get("entrainement_variantes", {}).get("sources_exclues") or []) + enreg + [
        x for x in os.environ.get("SOURCES_SANS", "").split(",") if x]))
    p = Panneau(os.environ.get("PANNEAU"), sans=sans_)
    note, sigma = z["note"], z["sigma"]
    out = sortie()
    t0 = time.time()
    journal = open(os.path.join(out, "ppo_journal_graine%d.jsonl" % g), "w")

    def j(st):
        journal.write(json.dumps(st) + "\n")
        journal.flush()
    pol, hist = ppo.entrainer(p, cfg, note, sigma, graine=g, journal=j)
    torch.save(pol.state_dict(), os.path.join(out, "ppo_graine%d.pt" % g))
    lignes = []
    # validation lue UNE SEULE FOIS, à l'étape 4 (architecte, 10/12/2026) : ici seulement si PPO_VALIDATION=1
    chaines = [("entrainement_2016_2019", "2015-12", 48)]
    if os.environ.get("PPO_VALIDATION") == "1":
        chaines.insert(0, ("validation", "2020-12", 24))
    for nom, debut, n in chaines:
        trace = ppo.derouler(pol, p, cfg, note, sigma, p.indice_mois(debut), n, deterministe=True)
        for x in trace:
            if not np.isfinite(x["bench"]):
                continue
            lignes.append({"graine": g, "chaine": nom, "mois": str(p.mois[x["a"]] + 1), "r": x["r"], "rp": x["rp"],
                           "bench": x["bench"], "frais": x["frais"], "rotation": x["rotation"], "liquidites": x["c"]})
    return g, lignes, time.time() - t0


def main():
    graines = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    proc = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tout = []
    with ProcessPoolExecutor(proc) as ex:
        for g, lignes, sec in ex.map(_tache, range(graines)):
            tout += lignes
            d = pd.DataFrame(lignes)
            for ch, x in d.groupby("chaine"):
                e = (x["rp"] - x["bench"]).values
                print("graine %d (%.0f s) %s : excédent %.2f %%/an, IR %.2f, rotation %.3f, liquidités %.3f" % (
                    g, sec, ch, 1200 * e.mean(), e.mean() / (e.std() + 1e-12) * np.sqrt(12), x["rotation"].mean(),
                    x["liquidites"].mean()), flush=True)
    pd.DataFrame(tout).to_csv(os.path.join(sortie(), "ppo_validation.csv"), index=False)


if __name__ == "__main__":
    main()
