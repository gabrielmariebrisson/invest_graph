"""PPO deuxième génération (ig/ppo_v2.py) — protocole à 8 BLOCS (architecte, 10/12/2026).

Blocs : chaque année 2013 → 2020 (mois de décision dont le rendement est un mois d'entraînement, hors stress). Pour
chaque bloc, le PPO est entraîné SANS ce bloc ni les 3 mois qui le bordent (purge), avec une normalisation et un
σ_cible calculés sur ses seuls mois d'apprentissage, puis évalué sur le bloc. Références, même exécuteur : règle fixe
de volatilité, alerte CUSUM (P3, sans apprentissage), scoreur seul, indice. Pour chaque variante avec RL : chaque
graine (« ppo ») et l'ENSEMBLE des graines (médiane, retour à la règle si désaccord > 15 %).
Critère écrit AVANT (architecte) : retenu si, à graine MÉDIANE (et pour l'ensemble), IR − IR_règle > 0 ET
IR − IR_scoreur > 0 sur ≥ 5 blocs sur 8, et si l'écart moyen à la règle est positif avec un intervalle bootstrap
(blocs) à 80 % au-dessus de 0. Sinon : la règle fixe (égalité = la règle).
Enfin, des PPO entraînés sur TOUS les mois d'entraînement sont enregistrés (validation non lue).

Usage : SCORES=scores_<variante> PPO_V2=ancre_norm|trois_niveaux|bruite_perturbe|rupture_residuel|rupture_dd|chef_lineaire|ens_abstention python scripts/entrainer_ppo_v2.py
        [graines=10] [iterations=300]
Sorties : resultats/verification/final_<SCORES>/ppo_v2_<variante>_blocs.csv et _resume.csv, ppo_v2_<variante>_g<g>.pt
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig import ppo_v2 as V2  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402

PURGE = 3
BASE = {"type": "continu", "beta": 1.0, "l2": 1e-3, "entropie": 1e-3, "epoques": 2, "minibatch": 128, "gamma": 0.3}
VARIANTES = {
    "ancre_norm": dict(BASE),
    "trois_niveaux": dict(BASE, type="discret", beta=0.0),
    "bruite_perturbe": dict(BASE, bruit=0.3, vol_bruit=0.2),
    # architectures (architecte, après la recherche cyber hiérarchique / variables de rupture / ensembles) :
    "rupture_residuel": dict(BASE, dim=16, cusum_obs=True),                       # A
    "rupture_dd": dict(BASE, dim=16, cusum_obs=True, dd=1.0),                     # A + récompense −drawdown
    "chef_lineaire": {"type": "chef", "l2": 1e-2, "entropie": 1e-3, "epoques": 2, "minibatch": 128, "gamma": 0.3},  # B
    "ens_abstention": dict(BASE, type="ensemble", dim=16, cusum_obs=True),       # C
}


def ir(serie):
    r = np.array([x["r"] for x in serie])
    return float(r.mean() / (r.std() + 1e-12) * np.sqrt(12)) if len(r) > 1 else np.nan


def gains(serie):
    """Gain annuel (excédent net sur le S&P, %/an) et perte maximale relative (log) du bloc — demande de l'utilisateur :
    l'IR seul ne dit pas combien ça rapporte."""
    r = np.array([x["r"] for x in serie])
    cum = np.cumsum(r)
    return {"excedent_an": float(np.expm1(r.mean() * 12)) if len(r) else np.nan,
            "perte_max": float((cum - np.maximum.accumulate(cum)).min()) if len(r) else np.nan}


def main():
    from ig.donnees.panneau import Panneau
    graines = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    nom, var = os.environ.get("SCORES", "scores"), os.environ.get("PPO_V2", "ancre_norm")
    # protocole (11/12/2026) : « wf » = walk-forward (apprentissage sur les mois PASSÉS du bloc seulement, normalisation
    # et σ_cible sur le contexte passé, CUSUM continu) ; « blocs » = protocole d'origine (mois passés ET futurs)
    protocole = os.environ.get("PROTOCOLE", "wf")
    V = dict(VARIANTES[var], cusum_continu=protocole == "wf")
    cfg = charger_config()
    z = np.load(chemin("donnees", "derive", nom + ".npz"))
    sans = sorted(set((cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
                      + ([str(x) for x in z["sans"]] if "sans" in z.files else [])))
    p = Panneau(os.environ.get("PANNEAU"), sans=sans, leger=True)   # PANNEAU : celui des notes (cohérence w_idx)
    note, sigma = z["note"], z["sigma"]
    out = chemin("resultats", "verification", "final_" + nom)
    os.makedirs(out, exist_ok=True)
    ent = [a for a in range(p.M) if periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
           and np.isfinite(note[a][p.dispo[a]]).any()]
    lignes = []
    for an in range(2013, 2021):
        bloc = [a for a in ent if str(p.mois[a]).startswith(str(an))]
        if len(bloc) < 3:
            continue
        if protocole == "wf":
            exclus = set(range(min(bloc) - PURGE, p.M))
            app = [a for a in ent if a not in exclus]
            if len(app) < 24:                                    # trop peu de passé pour apprendre : bloc sauté
                print("%d : %d mois d'apprentissage passés (< 24), bloc sauté" % (an, len(app)), flush=True)
                continue
            mois_norme = V2.mois_contexte_avant(p, cfg, min(bloc))
        else:
            exclus = set(range(min(bloc) - PURGE, max(bloc) + PURGE + 1))
            app = [a for a in ent if a not in exclus]
            mois_norme = app
        norme = V2.Norme(p, mois_norme)
        for regle in ("volatilite", "cusum", "scoreur", "indice"):
            s_ = V2.derouler(p, cfg, note, sigma, bloc, regle, norme, V=V)
            lignes.append({"bloc": an, "methode": regle, "graine": -1, "ir": ir(s_), **gains(s_)})
        pols = []
        for g in range(graines):
            t0 = time.time()
            pol, nm = V2.entrainer(p, cfg, note, sigma, g, exclus, V, iters, mois_norme=mois_norme)
            pols.append(pol)
            s = V2.derouler(p, cfg, note, sigma, bloc, "ppo", nm, [pol], V=V)
            lignes.append({"bloc": an, "methode": "ppo", "graine": g, "ir": ir(s), **gains(s),
                           "m_moy": float(np.mean([x["m"] for x in s])), "secondes": time.time() - t0})
            if V["type"] == "chef":                              # politique réellement apprise (tirage) : argmax
                s2 = V2.derouler(p, cfg, note, sigma, bloc, "ppo_argmax", nm, [pol], V=V)
                lignes.append({"bloc": an, "methode": "ppo_argmax", "graine": g, "ir": ir(s2), **gains(s2),
                               "m_moy": float(np.mean([x["m"] for x in s2]))})
        s = V2.derouler(p, cfg, note, sigma, bloc, "ensemble", nm, pols, V=V)
        lignes.append({"bloc": an, "methode": "ensemble", "graine": -1, "ir": ir(s), **gains(s),
                       "m_moy": float(np.mean([x["m"] for x in s])), "mois": len(bloc)})
        print("%d : règle %.2f, cusum %.2f, scoreur %.2f | PPO médian %.2f, ensemble %.2f" % (
            an, *[next(l_["ir"] for l_ in lignes if l_["bloc"] == an and l_["methode"] == mm)
                  for mm in ("volatilite", "cusum", "scoreur")],
            np.median([l_["ir"] for l_ in lignes if l_["bloc"] == an and l_["methode"] == "ppo"]),
            lignes[-1]["ir"]), flush=True)
    t = pd.DataFrame(lignes)
    suff = "" if protocole == "blocs" else "_wf"
    t.to_csv(os.path.join(out, "ppo_v2_%s%s_blocs.csv" % (var, suff)), index=False)
    # verdict : graine médiane, ensemble et CUSUM contre la règle et le scoreur
    piv = t[t.graine < 0].pivot_table(index="bloc", columns="methode", values="ir")
    piv["ppo_median"] = t[t.methode == "ppo"].groupby("bloc")["ir"].median()
    rng = np.random.default_rng(0)
    res = []
    for meth in ("ppo_median", "ensemble", "cusum"):
        d_r, d_s = piv[meth] - piv["volatilite"], piv[meth] - piv["scoreur"]
        boot = [d_r.sample(len(d_r), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
        gagne = int(((d_r > 0) & (d_s > 0)).sum())
        borne = float(np.percentile(boot, 10))
        seuil = int(np.ceil(0.625 * len(d_r)))               # 5 sur 8, ajusté si un bloc manque (relecteur-code)
        seuil6 = int(np.ceil(0.75 * len(d_r)))               # 6 sur 8 : multiplicité (≥ 7 variantes testées)
        res.append({"methode": meth, "blocs_gagnes": gagne, "blocs": len(d_r), "seuil": seuil,
                    "ecart_moyen_regle": float(d_r.mean()), "ic80_bas": borne,
                    "retenu": bool(gagne >= seuil and d_r.mean() > 0 and borne > 0),
                    "retenu_6_sur_8": bool(gagne >= seuil6 and d_r.mean() > 0
                                           and float(np.percentile(boot, 5)) > 0)})
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(out, "ppo_v2_%s%s_resume.csv" % (var, suff)), index=False)
    print(piv.round(2).to_string(), "\n", r.round(3).to_string(index=False), flush=True)
    # PPO finaux sur TOUS les mois d'entraînement (validation non lue)
    for g in range(graines):
        pol, _ = V2.entrainer(p, cfg, note, sigma, g, set(), V, iters, mois_norme=V2.mois_contexte_avant(p, cfg, p.M))
        torch.save(pol.state_dict(), os.path.join(out, "ppo_v2_%s%s_g%d.pt" % (var, suff, g)))
    print("PPO v2 finaux enregistrés dans %s (validation non lue)" % out, flush=True)


if __name__ == "__main__":
    main()
