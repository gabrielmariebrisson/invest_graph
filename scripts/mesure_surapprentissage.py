"""Sharpe dégonflé (DSR, Bailey & López de Prado 2014) et probabilité de sur-apprentissage du backtest (PBO par CSCV,
Bailey et al. 2017) sur TOUTES les configurations de scoreur mesurées en walk-forward 2013-2020 (11/12/2026 ; plan/06
les exigeait, 02 §4 : jamais codés).

Matrice T × N : excédent mensuel net (spread × rotation) sur le réplicat, portefeuille softmax(log w_idx + note) de
chaque graine, moyenné sur les graines d'une configuration (resultats/verification/ablation_notes/<config>_g<k>.npz).
Mois de rendement ≤ 2020-12 seulement (assert). PBO : S blocs contigus, toutes les combinaisons S/2 ; dans chaque
combinaison, la meilleure configuration en échantillon (IR) et son rang hors échantillon → logit ; PBO = P(logit ≤ 0).
DSR de la meilleure configuration : N essais = compteur d'essais (plan/11 : 46 variantes mesurées, ARG --essais),
variance des SR = variance entre configurations mesurées.

Usage : PANNEAU=<panneau des notes> python scripts/mesure_surapprentissage.py [--blocs 16] [--essais 46]
Sortie : resultats/verification/surapprentissage.csv et _matrice.csv
"""
import argparse
import glob
import itertools
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402

FIN = pd.Period("2020-12", "M")


def excedents(p, mois_dec, notes, cfg):
    out, w_prec, a_prec = {}, None, None
    for a, s in zip(mois_dec, notes):
        mr = p.mois[a] + 1
        if mr > FIN or periode_du_mois(mr, cfg) != "entrainement":
            continue
        d = p.dispo[a] & np.isfinite(p.ret[a]) & np.isfinite(s)
        if d.sum() < 50:
            continue
        lg = np.where(d, np.log(np.maximum(p.w_idx[a], 1e-12)) + s, -np.inf)
        w = np.exp(lg - lg.max())
        w /= w.sum()
        wi = np.where(d, p.w_idx[a], 0.0)
        wi /= wi.sum()
        r = np.nan_to_num(p.ret[a])
        frais = 0.0 if (w_prec is None or a != a_prec + 1) else float((np.abs(w - w_prec) * p.spread[a]).sum())
        out[str(mr)] = float(w @ r - wi @ r - frais)
        w_prec, a_prec = w, a
    return pd.Series(out)


def pbo_cscv(M, S=16):
    T, N = M.shape
    blocs = np.array_split(np.arange(T), S)
    logits = []
    for comb in itertools.combinations(range(S), S // 2):
        ins = np.concatenate([blocs[k] for k in comb])
        oos = np.concatenate([blocs[k] for k in range(S) if k not in comb])
        sr_i = M[ins].mean(0) / (M[ins].std(0) + 1e-12)
        sr_o = M[oos].mean(0) / (M[oos].std(0) + 1e-12)
        n_star = int(np.argmax(sr_i))
        rang = (sr_o < sr_o[n_star]).sum() + 0.5 * ((sr_o == sr_o[n_star]).sum() - 1) + 1
        w = rang / (N + 1)
        logits.append(np.log(w / (1 - w)))
    logits = np.array(logits)
    return float((logits <= 0).mean()), float(np.median(logits)), len(logits)


def dsr(x, n_essais, var_sr):
    """x : excédents mensuels de la meilleure configuration ; SR et seuils en unités MENSUELLES."""
    T = len(x)
    sr = x.mean() / x.std()
    g3 = pd.Series(x).skew()
    g4 = pd.Series(x).kurt() + 3
    em = 0.5772156649
    sr0 = np.sqrt(var_sr) * ((1 - em) * norm.ppf(1 - 1 / n_essais) + em * norm.ppf(1 - 1 / (n_essais * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(norm.cdf(z)), float(sr * np.sqrt(12)), float(sr0 * np.sqrt(12))


def main():
    from ig.donnees.panneau import Panneau
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocs", type=int, default=16)
    ap.add_argument("--essais", type=int, default=46)
    A = ap.parse_args()
    cfg = charger_config()
    p = Panneau(os.environ.get("PANNEAU"), sans=[], leger=True)
    idx_mois = {str(m): a for a, m in enumerate(p.mois)}
    fichiers = sorted(glob.glob(chemin("resultats", "verification", "ablation_notes", "*_g*.npz")))
    par_cfg = {}
    for f in fichiers:
        nom = re.sub(r"_g\d+\.npz$", "", os.path.basename(f))
        par_cfg.setdefault(nom, []).append(f)
    cols = {}
    for nom, fs in par_cfg.items():
        ss = []
        for f in fs:
            z = np.load(f)
            mois_dec = [int(m) if str(m).isdigit() else idx_mois[str(m)] for m in z["mois"]]
            ss.append(excedents(p, mois_dec, z["notes"], cfg))
        cols[nom] = pd.concat(ss, axis=1).mean(1)
        print("%-28s %2d graines, IR %.2f" % (nom, len(fs), cols[nom].mean() / cols[nom].std() * np.sqrt(12)),
              flush=True)
    Mdf = pd.DataFrame(cols).dropna()
    assert pd.PeriodIndex(Mdf.index, freq="M").max() <= FIN
    Mdf.to_csv(chemin("resultats", "verification", "surapprentissage_matrice.csv"))
    M = Mdf.values
    pbo, logit_med, n_comb = pbo_cscv(M, A.blocs)
    ir = M.mean(0) / M.std(0) * np.sqrt(12)
    best = int(np.argmax(ir))
    var_sr = float(np.var(M.mean(0) / M.std(0), ddof=1))
    d, sr_an, sr0_an = dsr(M[:, best], A.essais, var_sr)
    res = pd.DataFrame([{"configurations": M.shape[1], "mois": M.shape[0], "blocs": A.blocs, "combinaisons": n_comb,
                         "pbo": pbo, "logit_median": logit_med, "meilleure": Mdf.columns[best], "ir_meilleure": sr_an,
                         "essais": A.essais, "sr0_annuel": sr0_an, "dsr": d}])
    res.to_csv(chemin("resultats", "verification", "surapprentissage.csv"), index=False)
    print(res.T.to_string(header=False))


if __name__ == "__main__":
    main()
