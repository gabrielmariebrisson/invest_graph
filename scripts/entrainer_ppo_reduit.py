"""PPO RÉDUIT sur les notes d'un scoreur final (étape 3, 10/12/2026) — ig/ppo_reduit.py.

Protocole (architecte) : deux BLOCS de mois d'entraînement, 2013-2016 et 2017-2020. Pour chaque bloc, le PPO est
entraîné SANS ce bloc ni les 12 mois qui le bordent (purge), puis évalué sur le bloc contre trois références, avec le
même exécuteur (spread, ordre minimal) : la règle fixe de volatilité (σ_cible = médiane des mois d'entraînement du pli,
fixée avant), le scoreur seul (m = 1, c = 0) et l'indice. Critère écrit AVANT : le PPO n'est retenu que s'il bat la
règle fixe ET le scoreur seul (IR) sur les DEUX blocs, pour la majorité des graines.
Enfin un PPO entraîné sur TOUS les mois d'entraînement est enregistré (pour la validation, étape 4) : la validation
n'est PAS lue ici.

Usage : SCORES=scores_<variante> [PPO_VARIANTE=base|obs_reduite|sans_liq|residuel|libre|libre_long] python scripts/entrainer_ppo_reduit.py [graines=3] [iterations=300]
Sorties : resultats/verification/final_<SCORES>/ppo_reduit_blocs.csv, ppo_reduit_mois.csv, ppo_reduit_g<g>.pt
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig import ppo_reduit as R  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402

BLOCS = {"2013-2016": ("2013-01", "2016-12"), "2017-2020": ("2017-01", "2020-12")}
# variantes (10/12/2026, après l'échec du PPO réduit sur 2017-2020) : PPO_VARIANTE=<nom>
VARIANTES_PPO = {
    "base": {},
    "obs_reduite": {"obs_colonnes": ["vol_sp_1m", "vix", "vix_var_1m", "dispersion_1m"]},
    "sans_liq": {"sans_liquidites": True, "m_min": 0.5, "m_max": 1.5},
    "residuel": {"residuel": True, "ecart_residuel": 0.3, "sans_liquidites": True},
    # plus de LIBERTÉ (demande de l'utilisateur) : bornes arbitraires retirées — m ∈ [−1, 4] (m < 0 : parier contre le
    # scoreur, toujours sans vente à découvert), liquidités jusqu'à 100 %, réseau plus grand, exploration plus large
    "libre": {"m_min": -1.0, "m_max": 4.0, "dim": 64, "log_std_init": -0.5},
    "libre_long": {"m_min": -1.0, "m_max": 4.0, "dim": 64, "log_std_init": -0.5, "iterations": 600,
                   "chaine_mois": 24},
}
PURGE = 12


def resume(serie):
    r = np.array([x["r"] for x in serie])
    cum = np.cumsum(r)
    return {"excedent_an": float(np.expm1(r.mean() * 12)), "ir": float(r.mean() / (r.std() + 1e-12) * np.sqrt(12)),
            "perte_max_relative": float((cum - np.maximum.accumulate(cum)).min()), "mois": len(r),
            "m_moy": float(np.mean([x["m"] for x in serie])), "c_moy": float(np.mean([x["c"] for x in serie])),
            "frais_an": float(np.mean([x["frais"] for x in serie]) * 12)}


def main():
    from ig.donnees.panneau import Panneau
    graines = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else None
    nom = os.environ.get("SCORES", "scores")
    cfg = charger_config()
    var = os.environ.get("PPO_VARIANTE", "base")
    cfg.setdefault("ppo_reduit", {}).update(VARIANTES_PPO[var])
    if "chaine_mois" in VARIANTES_PPO[var]:                # longueur des chaînes : réglage du PPO commun
        cfg["ppo"]["chaine_mois"] = VARIANTES_PPO[var]["chaine_mois"]
    suf = "" if var == "base" else "_" + var
    z = np.load(chemin("donnees", "derive", nom + ".npz"))
    sans = sorted(set((cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
                      + ([str(x) for x in z["sans"]] if "sans" in z.files else [])))
    p = Panneau(sans=sans, leger=True)
    note, sigma = z["note"], z["sigma"]
    out = chemin("resultats", "verification", "final_" + nom)
    os.makedirs(out, exist_ok=True)
    ent = [a for a in range(p.M) if periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
           and np.isfinite(note[a][p.dispo[a]]).any()]
    lignes, mois_l = [], []
    for nb, (d0, d1) in BLOCS.items():
        bloc = [a for a in ent if d0 <= str(p.mois[a]) <= d1]
        if not bloc:
            continue
        exclus = set(range(min(bloc) - PURGE, max(bloc) + PURGE + 1))
        app = [a for a in ent if a not in exclus]
        sig_c = R.sigma_cible(p, cfg, app)
        for regle in ("volatilite", "scoreur", "indice"):
            s = R.derouler(p, cfg, note, sigma, bloc, regle, sig_c=sig_c)
            lignes.append({"bloc": nb, "regle": regle, "graine": -1, **resume(s)})
            mois_l += [{"bloc": nb, "regle": regle, "graine": -1, **x} for x in s]
        for g in range(graines):
            t0 = time.time()
            pol = R.entrainer(p, cfg, note, sigma, graine=g, iterations=iters, exclus=exclus)
            s = R.derouler(p, cfg, note, sigma, bloc, "ppo", pol=pol)
            lignes.append({"bloc": nb, "regle": "ppo", "graine": g, **resume(s), "secondes": time.time() - t0})
            mois_l += [{"bloc": nb, "regle": "ppo", "graine": g, **x} for x in s]
            print("%s graine %d : PPO IR %.2f (m moyen %.2f, liquidités %.1f %%) — %.0f s" % (
                nb, g, lignes[-1]["ir"], lignes[-1]["m_moy"], 100 * lignes[-1]["c_moy"], time.time() - t0), flush=True)
    t = pd.DataFrame(lignes)
    t.to_csv(os.path.join(out, "ppo_reduit%s_blocs.csv" % suf), index=False)
    pd.DataFrame(mois_l).to_csv(os.path.join(out, "ppo_reduit%s_mois.csv" % suf), index=False)
    print(t.groupby(["bloc", "regle"])[["excedent_an", "ir", "perte_max_relative", "m_moy", "c_moy"]].mean()
          .round(3).to_string(), flush=True)
    # PPO final sur TOUS les mois d'entraînement (validation non lue ici)
    for g in range(graines):
        pol = R.entrainer(p, cfg, note, sigma, graine=g, iterations=iters)
        torch.save(pol.state_dict(), os.path.join(out, "ppo_reduit%s_g%d.pt" % (suf, g)))
    print("PPO réduits finaux enregistrés dans %s (validation non lue)" % out, flush=True)


if __name__ == "__main__":
    main()
