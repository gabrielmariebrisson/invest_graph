"""Étape 4 — VALIDATION 2021-2022, lue UNE SEULE FOIS (décision de l'utilisateur, 11/12/2026).

Compare, sur les 24 mois de validation jamais utilisés pour entraîner ni choisir :
- les 3 scoreurs retenus (notes figées à 2020-12, étape 2) SEULS ;
- les mêmes avec la RÈGLE FIXE de volatilité (gérant retenu faute de PPO retenu) ;
- B chef_lineaire sur le GNN (10 PPO finaux entraînés sur tous les mois d'entraînement, graine médiane et ensemble),
  ajouté par l'utilisateur comme candidat de justesse (5/8 blocs, IC80 bas −0,002) — EXCEPTION au critère ;
- le S&P 500.
Les critères sont écrits AVANT la lecture dans resultats/verification/validation_2021_2022_criteres.md (refus de
relancer si le fichier de résultats existe déjà : une seule lecture). Chaque lecture est notée dans
resultats/journal_test.jsonl. La période de test (≥ 2023) n'est jamais chargée (ig/periodes.py).

Usage : python scripts/valider_2021_2022.py
"""
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig import ppo_v2 as V2  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402

SCOREURS = ["scores_m_d32_lin50_sans_voisins", "scores_m_d32_sans_voisins", "scores_m_gnn_d32_lin50"]
CANDIDAT = ("scores_m_gnn_d32_lin50", "chef_lineaire")
OUT = chemin("resultats", "verification", "validation_2021_2022.csv")
CRITERES = chemin("resultats", "verification", "validation_2021_2022_criteres.md")

TEXTE_CRITERES = """# Validation 2021-2022 — critères écrits AVANT la lecture (%s)

Mesures sur les 24 mois de validation (rendement de 2021-01 à 2022-12), nettes de frais, excédent sur le S&P 500.

1. **Un scoreur « bat le S&P 500 en validation »** si : excédent annualisé > 0, IR > 0, ET l'excédent reste > 0 sans
   ses 3 meilleurs mois. Sinon : « ne bat pas » (ou « fragile » si seul le retrait des 3 meilleurs mois le fait
   passer sous 0).
2. **La règle fixe est préférée au scoreur seul** si son IR est supérieur ; on rapporte aussi l'écart de gain et de
   perte maximale (choix rendement / régularité laissé à l'utilisateur).
3. **B chef_lineaire (GNN) — candidat d'exception** : retenu comme gérant seulement s'il bat la règle fixe sur le
   même scoreur EN IR ET EN GAIN (graine médiane), ET si l'ensemble des 10 graines va dans le même sens. Sinon la
   règle fixe reste le gérant.
4. **Hypothèse de l'utilisateur à trancher** : « le GNN généralise mieux dans le temps ». Confirmée si le GNN
   (seul ou avec la règle) a le meilleur IR des 3 scoreurs en validation, OU la plus faible baisse d'IR du scoreur
   seul entre 2013-2020 (tableau final à 30 graines : 1,21 / 1,13 / 0,91 pour lin50 sans voisins / sans voisins /
   GNN) et 2021-2022.
5. Aucune modification de modèle après cette lecture ne pourra être jugée sur 2021-2022 (lue une seule fois).
"""


def ir(r):
    r = np.asarray(r)
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(12)) if len(r) > 1 else np.nan


def mesures(serie, bench):
    r = np.array([x["r"] for x in serie])
    cum = np.cumsum(r)
    sans3 = np.sort(r)[:-3]
    return {"mois": len(r), "excedent_an_%": 100 * np.expm1(r.mean() * 12), "ir": ir(r),
            "excedent_sans_3_meilleurs_%": 100 * np.expm1(sans3.mean() * 12),
            "perte_max_relative_%": 100 * np.expm1((cum - np.maximum.accumulate(cum)).min()),
            "excedent_2021_%": 100 * np.expm1(r[:12].sum()), "excedent_2022_%": 100 * np.expm1(r[12:].sum()),
            "m_moyen": float(np.mean([x["m"] for x in serie])),
            "sp500_total_an_%": 100 * (np.prod(1 + bench) ** (12 / len(bench)) - 1)}


def main():
    if os.path.exists(OUT):
        sys.exit("Validation déjà lue (%s) : une seule lecture autorisée." % OUT)
    from ig.donnees.panneau import Panneau
    if not os.path.exists(CRITERES):
        with open(CRITERES, "w", encoding="utf-8") as f:
            f.write(TEXTE_CRITERES % datetime.date.today().isoformat())
    cfg = charger_config()
    lignes = []
    for nom in SCOREURS:
        z = np.load(chemin("donnees", "derive", nom + ".npz"))
        sans = sorted(set((cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
                          + ([str(x) for x in z["sans"]] if "sans" in z.files else [])))
        p = Panneau(sans=sans, leger=True)
        note, sigma = z["note"], z["sigma"]
        val = [a for a in range(p.M) if periode_du_mois(p.mois[a] + 1, cfg) == "validation"
               and np.isfinite(note[a][p.dispo[a]]).any()]
        assert len(val) == 24, "attendu 24 mois de validation, trouvé %d" % len(val)
        bench = np.array([float(p.bench[a]) for a in val])
        ent = [a for a in range(p.M) if periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
               and np.isfinite(note[a][p.dispo[a]]).any()]
        norme = V2.Norme(p, ent)                               # normalisation : mois d'entraînement seulement
        for regle in ("scoreur", "volatilite", "indice"):
            s = V2.derouler(p, cfg, note, sigma, val, regle, norme)
            lignes.append({"scoreur": nom.replace("scores_", ""), "methode": regle, **mesures(s, bench)})
        if nom == CANDIDAT[0]:
            V = V2_VARIANTE(CANDIDAT[1])
            pols, nm = [], None
            for g in range(10):
                pol, nm = V2.entrainer(p, cfg, note, sigma, g, set(), V, iterations=0)   # structure + normalisation
                f = chemin("resultats", "verification", "final_" + nom, "ppo_v2_%s_g%d.pt" % (CANDIDAT[1], g))
                pol.load_state_dict(torch.load(f))
                pol.eval()
                pols.append(pol)
            par_graine = [mesures(V2.derouler(p, cfg, note, sigma, val, "ppo", nm, [q], V=V), bench) for q in pols]
            med = pd.DataFrame(par_graine).median(numeric_only=True).to_dict()
            lignes.append({"scoreur": nom.replace("scores_", ""), "methode": "B_chef_lineaire_mediane", **med})
            s = V2.derouler(p, cfg, note, sigma, val, "ensemble", nm, pols, V=V)
            lignes.append({"scoreur": nom.replace("scores_", ""), "methode": "B_chef_lineaire_ensemble",
                           **mesures(s, bench)})
    t = pd.DataFrame(lignes)
    t.to_csv(OUT, index=False)
    with open(chemin("resultats", "journal_test.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"quand": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "script": "valider_2021_2022.py",
                            "usage": "VALIDATION 2021-2022 lue une seule fois (étape 4) ; aucune donnée de test",
                            "mois": ["2021-01", "2022-12"], "n_mois": 24,
                            "decision": "utilisateur, 11/12/2026 (validation avec B chef_lineaire sur GNN)"},
                           ensure_ascii=False) + "\n")
    pd.set_option("display.width", 250)
    print(t.round(2).to_string(index=False))


def V2_VARIANTE(nom):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from entrainer_ppo_v2 import VARIANTES
    return VARIANTES[nom]


if __name__ == "__main__":
    main()
