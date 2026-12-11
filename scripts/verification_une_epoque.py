"""Vérification de la chaîne complète avec UNE époque (aucun entraînement réel, aucune lecture de la validation).

1. scoreur : walk-forward complet, 1 époque par mois, 2 graines → donnees/derive/scores_verif.npz
2. PPO : 1 itération (collecte de chaînes de 12 mois sur des mois d'entraînement) et 1 époque de mise à jour
3. trace d'une chaîne d'entraînement (2018) avec la politique obtenue → resultats/verification/
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ig import charger_config, chemin, ppo, scoreur  # noqa: E402
from ig.donnees.panneau import Panneau  # noqa: E402


def main():
    out = chemin("resultats", "verification")
    os.makedirs(out, exist_ok=True)
    cfg = charger_config(scoreur={"epoques": 1, "epoques_suite": 1, "graines": 2, "processus": 2},
                         ppo={"iterations": 1, "epoques": 1})
    t = time.time()
    _, note, sigma = scoreur.walk_forward(cfg, nom="scores_verif", verbose=False)
    p = Panneau()
    ok = np.isfinite(note).any(1)
    print("scoreur 1 époque : %.0f s ; mois notés %s → %s (%d)" % (time.time() - t, p.mois[ok][0], p.mois[ok][-1],
                                                                   ok.sum()), flush=True)
    t = time.time()
    pol, hist = ppo.entrainer(p, cfg, note, sigma, graine=0, iterations=1)
    print("PPO 1 itération, 1 époque : %.0f s" % (time.time() - t))
    print(json.dumps(hist, indent=1))
    torch.save(pol.state_dict(), os.path.join(out, "politique_1iter.pt"))
    a0 = p.indice_mois("2018-01")
    trace = ppo.derouler(pol, p, cfg, note, sigma, a0, 12, deterministe=False)
    for x in trace:
        print(p.mois[x["a"]] + 1, "r=%.4f rp=%.4f bench=%.4f frais=%.5f rot=%.3f c=%.3f lignes=%d" % (
            x["r"], x["rp"], x["bench"], x["frais"], x["rotation"], x["c"], (x["w"] > 0).sum()))
    np.savez(os.path.join(out, "trace.npz"), **{k: np.array([x[k] for x in trace]) for k in trace[0]})
    json.dump(hist, open(os.path.join(out, "ppo_hist.json"), "w"))


if __name__ == "__main__":
    main()
