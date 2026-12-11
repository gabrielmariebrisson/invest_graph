"""Témoins manquants du scoreur (11/12/2026 ; 05 §7.2 et §12 : banc Qlib, LightGBM ≥ réseaux et GNN avec des
caractéristiques riches ; 05 §3 : politique paramétrique linéaire de Brandt-Santa-Clara-Valkanov comme témoin minimal).

- « lgbm » : LightGBM, cible = rang gaussien du rendement RÉSIDUEL au secteur (ig.scoreur.cible_rangs), 398 colonnes,
  réentraîné tous les `pas` mois sur la fenêtre du scoreur (mêmes mois, embargo compris) ;
- « bsv » : politique linéaire à K caractéristiques (mom_12_1, mom_1, taille, bm, ep, sp, gp_actifs, roe, beta_12m,
  vol_12m, idio_12m), même objectif « ir » que le scoreur (ig.scoreur.entrainer, lineaire=True), démarrage à chaud
  mensuel.
Comparaison ÉQUITABLE indépendante de l'échelle des notes : chaque modèle est mesuré à erreur de suivi ex ante égale
(ig.construction, mode « te », 3 %/an) ET en softmax m = 1 sur la note z-scorée. Mois de rendement ≤ 2020-12.

Critère écrit AVANT (11/12/2026) : si un témoin atteint, à TE 3 %, un IR résiduel factoriel ≥ celui du meilleur
scoreur (0,84, construction_m_d32_lin50_sans_voisins.csv) − 0,1, la complexité du scoreur n'est pas justifiée.

Usage : PANNEAU=<panneau> python scripts/temoins.py lgbm|bsv [graines=3] [pas=6]  (un témoin par processus)
Sortie : resultats/verification/temoins.csv, notes dans resultats/verification/ablation_notes/temoin_<nom>_g<k>.npz
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig import fenetres  # noqa: E402  (sans torch : LightGBM et torch ne cohabitent pas)
from ig.construction import RisqueActif, construire, indice_normalise  # noqa: E402
from ig.periodes import periode_du_mois, mois as _mois  # noqa: E402
from diagnostic_factoriel import facteurs, regresser  # noqa: E402

FIN = pd.Period("2020-12", "M")
BSV = ["mom_12_1", "mom_1", "taille", "bm", "ep", "sp", "gp_actifs", "roe", "beta_12m", "vol_12m", "idio_12m"]


def mois_decision(p, cfg):
    S = cfg["scoreur"]
    gel = _mois(S["geler_apres"])
    return [a for a in range(p.M) if np.isfinite(p.bench[a]) and p.mois[a] <= gel and p.mois[a] + 1 <= FIN
            and periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
            and len(fenetres.mois_entrainement(p, a, cfg)) >= int(S["fenetre_min_mois"])]


def notes_lgbm(p, cfg, graine, pas):
    import lightgbm as lgb
    dec = mois_decision(p, cfg)
    out, mod = {}, None
    for k, a in enumerate(dec):
        if k % pas == 0:
            idx = fenetres.mois_entrainement(p, a, cfg)
            y = fenetres.cible_rangs(p, idx, residuelle=True)
            Xs = p.X[idx].reshape(-1, p.F)
            ys = y.reshape(-1)
            ok = np.isfinite(ys) & p.dispo[idx].reshape(-1)
            # API native (scikit-learn absent ; pip interdit) — mêmes réglages que LGBMRegressor
            params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 200,
                      "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.5, "lambda_l2": 1.0,
                      "seed": graine, "verbose": -1, "num_threads": 4}
            mod = lgb.train(params, lgb.Dataset(Xs[ok], ys[ok]), num_boost_round=300)
        out[a] = mod.predict(np.nan_to_num(p.X[a])).astype(np.float32)
    return out


def notes_bsv(p, cfg, graine):
    from ig import scoreur
    cols = [p.meta["colonnes"].index(c) for c in BSV if c in p.meta["colonnes"]]
    x = np.ascontiguousarray(p.X[:, :, cols])
    dec = mois_decision(p, cfg)
    out, mod = {}, None
    S = cfg["scoreur"]
    for k, a in enumerate(dec):
        idx = scoreur.mois_entrainement(p, a, cfg)
        mod = scoreur.entrainer(p, idx, 30_000 + 100 * graine + k, cfg, variante={"lineaire": True}, x=x, modele=mod,
                                epoques=None if k == 0 else int(S.get("epoques_suite", 30)))
        out[a] = scoreur.predire(mod, p, [a], x=x)[0]
    return out


def mesurer(p, cfg, notes, F, risques):
    res = {}
    for nom_c, mode in (("softmax_z", "softmax"), ("te3", "te")):
        ser, w_prec, a_prec = {}, None, None
        for a in sorted(notes):
            d = p.dispo[a] & np.isfinite(p.ret[a]) & np.isfinite(notes[a])
            if d.sum() < 50:
                continue
            s = notes[a].astype(np.float64)
            s = np.where(d, (s - s[d].mean()) / max(s[d].std(), 1e-9), 0.0)
            if mode == "te" and a not in risques:
                risques[a] = RisqueActif(p.ret, a, d)
            w = construire(s, p.w_idx[a], d, mode, te_cible=0.03, risque=risques.get(a))
            wi = indice_normalise(p.w_idx[a], d)
            r = np.nan_to_num(p.ret[a])
            tr = 0.0 if (w_prec is None or a != a_prec + 1) else float((np.abs(w - w_prec) * p.spread[a]).sum())
            ser[p.mois[a] + 1] = float((w - wi) @ r - tr)
            w_prec, a_prec = w, a
        e = pd.Series(ser)
        assert e.index.max() <= FIN
        x = e.to_frame("e").join(F, how="inner")
        reg = regresser(x["e"].values, x[F.columns])
        res.update({nom_c + "_excedent_an": e.mean() * 12, nom_c + "_ir": e.mean() / e.std() * np.sqrt(12),
                    nom_c + "_ir_residuel": reg["ir_residuel"]})
    return res


def main():
    from ig.donnees.panneau import Panneau
    cfg = charger_config()
    noms = (sys.argv[1] if len(sys.argv) > 1 else "lgbm,bsv").split(",")
    graines = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    pas = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    p = Panneau(os.environ.get("PANNEAU"), sans=[], leger=True)
    F = facteurs()
    risques, lignes = {}, []
    for nom in noms:
        tout = []
        for g in range(graines):
            t0 = time.time()
            n = notes_lgbm(p, cfg, g, pas) if nom == "lgbm" else notes_bsv(p, cfg, g)
            ms = sorted(n)
            np.savez_compressed(chemin("resultats", "verification", "ablation_notes", "temoin_%s_g%d.npz" % (nom, g)),
                                mois=np.array(ms), notes=np.stack([n[a] for a in ms]))
            r = mesurer(p, cfg, n, F, risques)
            lignes.append({"temoin": nom, "graine": g, "secondes": time.time() - t0, **r})
            tout.append(n)
            print(pd.DataFrame(lignes[-1:]).round(3).to_string(index=False), flush=True)
        moy = {a: np.nanmean([t[a] for t in tout], 0) for a in tout[0]}   # ensemble des graines (notes brutes)
        lignes.append({"temoin": nom, "graine": -1, **mesurer(p, cfg, moy, F, risques)})
        print(pd.DataFrame(lignes[-1:]).round(3).to_string(index=False), flush=True)
    pd.DataFrame(lignes).to_csv(chemin("resultats", "verification", "temoins_%s.csv" % "_".join(noms)), index=False)


if __name__ == "__main__":
    main()
