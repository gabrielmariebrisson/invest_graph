"""Diagnostic factoriel de l'excédent (11/12/2026, recherche internet §2.3 et état de l'art local §2) : l'IR 2013-2020
des scoreurs est-il une prime de style (momentum, bêta, taille, faible risque) ou de la sélection de titres ?

Pour chaque fichier de notes : portefeuille w = softmax(log w_idx + m·note) (scoreur seul, m = 1), excédent mensuel net
du spread × rotation sur le RÉPLICAT (comme l'ablation) et sur ^SP500TR (comme le PPO), mois de rendement ≤ 2020-12
hors stress SEULEMENT (assert). Régression MCO de l'excédent sur : Mkt-RF, SMB, HML, RMW, CMA (French 5 facteurs),
Mom (French), BAB et QMJ (AQR, États-Unis) ; erreurs types de Newey-West (3 retards). Sorties : alpha annuel, t,
IR résiduel (alpha / écart-type résiduel × √12), bêtas, R².

Critère écrit AVANT la lecture (11/12/2026) : si l'IR résiduel (alpha) tombe sous 0,4 pour le meilleur scoreur, la
construction du portefeuille (plafonds, neutralité bêta/taille, budget d'erreur de suivi) devient prioritaire sur
toute amélioration du signal.

Usage : PANNEAU=<panneau.npz> python scripts/diagnostic_factoriel.py scores_m_gnn_d32_lin50 scores_m_d32_lin50_sans_voisins …
Sortie : resultats/verification/diagnostic_factoriel.csv (+ _mois.csv : séries d'excédent).
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402

FIN = pd.Period("2020-12", "M")


def _french(fichier, colonnes):
    with zipfile.ZipFile(chemin("donnees", "brut", "french", fichier)) as z:
        txt = z.read(z.namelist()[0]).decode("latin-1")
    lignes, dedans = [], False
    for l in txt.splitlines():
        t = l.strip()
        if t.startswith(",") and not dedans:
            dedans, entete = True, [c.strip() for c in t.split(",")]
            continue
        if dedans:
            parts = [c.strip() for c in t.split(",")]
            if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 6:
                if lignes:
                    break
                continue
            lignes.append(parts)
    d = pd.DataFrame(lignes, columns=entete)
    d.index = pd.PeriodIndex([pd.Period(x[:4] + "-" + x[4:], "M") for x in d.iloc[:, 0]])
    return d[colonnes].astype(float) / 100


def _aqr(fichier, feuille):
    d = pd.read_excel(chemin("donnees", "brut", "aqr", fichier), sheet_name=feuille, header=18)
    d = d[["DATE", "USA"]].dropna()
    d.index = pd.PeriodIndex(pd.to_datetime(d["DATE"], format="%m/%d/%Y"), freq="M")
    return d["USA"].astype(float)


def facteurs():
    f = _french("F-F_Research_Data_5_Factors_2x3_CSV.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA"])
    f = f.join(_french("F-F_Momentum_Factor_CSV.zip", ["Mom"]), how="inner")
    f["BAB"] = _aqr("Betting-Against-Beta-Equity-Factors-Monthly.xlsx", "BAB Factors")
    f["QMJ"] = _aqr("Quality-Minus-Junk-Factors-Monthly.xlsx", "QMJ Factors")
    return f


def newey_west(X, e, lags=3):
    n = len(e)
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += w * (G + G.T)
    return np.sqrt(np.diag(XtX_inv @ S @ XtX_inv) * n / (n - X.shape[1]))


def series(p, note, cfg, m=1.0):
    out, w_prec, a_prec = [], None, None
    for a in range(p.M):
        mr = p.mois[a] + 1
        if mr > FIN or periode_du_mois(mr, cfg) != "entrainement" or not np.isfinite(p.bench[a]):
            continue
        d = p.dispo[a] & np.isfinite(p.ret[a]) & np.isfinite(note[a])
        if d.sum() < 50:
            continue
        lg = np.where(d, np.log(np.maximum(p.w_idx[a], 1e-12)) + m * note[a], -np.inf)
        w = np.exp(lg - lg.max())
        w /= w.sum()
        wi = np.where(d, p.w_idx[a], 0.0)
        wi /= wi.sum()
        r = np.nan_to_num(p.ret[a])
        frais = 0.0 if (w_prec is None or a != a_prec + 1) else float((np.abs(w - w_prec) * p.spread[a]).sum())
        out.append({"mois": mr, "exc_replicat": float(w @ r - wi @ r - frais),
                    "exc_sp500tr": float(w @ r - frais - p.bench[a]), "replicat_moins_sp": float(wi @ r - p.bench[a])})
        w_prec, a_prec = w, a
    d = pd.DataFrame(out).set_index("mois")
    assert d.index.max() <= FIN, "mois postérieur à 2020-12 lu"
    return d


def regresser(y, F):
    X = np.column_stack([np.ones(len(F)), F.values])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    se = newey_west(X, e)
    r2 = 1 - e.var() / y.var()
    res = {"alpha_an": b[0] * 12, "t_alpha": b[0] / se[0], "ir_brut": y.mean() / y.std() * np.sqrt(12),
           "ir_residuel": b[0] / e.std() * np.sqrt(12), "r2": r2, "mois": len(y)}
    for k, c in enumerate(F.columns):
        res["b_" + c] = b[k + 1]
        res["t_" + c] = b[k + 1] / se[k + 1]
    return res


def main():
    from ig.donnees.panneau import Panneau
    cfg = charger_config()
    F = facteurs()
    noms = sys.argv[1:] or ["scores_m_gnn_d32_lin50", "scores_m_d32_lin50_sans_voisins", "scores_m_d32_sans_voisins"]
    lignes, tout = [], []
    p = None
    for nom in noms:
        z = np.load(chemin("donnees", "derive", nom + ".npz"))
        sans = [str(x) for x in z["sans"]] if "sans" in z.files else []
        p = Panneau(os.environ.get("PANNEAU"), sans=sans, leger=True)
        s = series(p, z["note"], cfg)
        s = s.join(F, how="inner")
        for cible in ("exc_replicat", "exc_sp500tr"):
            r = regresser(s[cible].values, s[F.columns])
            lignes.append({"scores": nom, "cible": cible, **r})
        # modèle réduit (marché + momentum + BAB) : lecture des 3 paris relevés dans 03
        r = regresser(s["exc_replicat"].values, s[["Mkt-RF", "Mom", "BAB", "SMB"]])
        lignes.append({"scores": nom, "cible": "exc_replicat_4f", **r})
        tout.append(s.assign(scores=nom))
    t = pd.DataFrame(lignes)
    t.to_csv(chemin("resultats", "verification", "diagnostic_factoriel.csv"), index=False)
    pd.concat(tout).to_csv(chemin("resultats", "verification", "diagnostic_factoriel_mois.csv"))
    col = ["scores", "cible", "mois", "ir_brut", "alpha_an", "t_alpha", "ir_residuel", "r2"]
    print(t[col].round(3).to_string(index=False))
    print(t[["scores", "cible"] + [c for c in t.columns if c.startswith("b_")]].round(3).to_string(index=False))
    print(t[["scores", "cible"] + [c for c in t.columns if c.startswith("t_") and c != "t_alpha"]].round(2)
          .to_string(index=False))


if __name__ == "__main__":
    main()
