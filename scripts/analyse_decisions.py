"""Pourquoi le modèle choisit-il ce qu'il choisit ? (demande de l'utilisateur du 09/12/2026). Analyse des DÉCISIONS
du scoreur (notes → portefeuille w = softmax(log w_indice + note)) d'une variante, graines combinées, sur les mois
d'ENTRAÎNEMENT notés hors échantillon (walk-forward ≤ 2020-12, hors stress). Aucun mois de validation ni de test.

1. Attribution de Brinson (par mois, secteurs FF49) : excédent = ALLOCATION Σ_s (W_s − B_s)(R_s^B − R^B)
   + SÉLECTION Σ_s W_s (R_s^W − R_s^B) [+ interaction incluse dans la sélection] ; frais à part.
2. Expositions actives : Σ_i (w_i − b_i) · z_i pour des caractéristiques standardisées en coupe (taille, bêta,
   momentum, valeur, volatilité…), et leur lien avec l'excédent du mois.
3. Ce qui pilote les notes : corrélation de rang moyenne (en coupe) entre la note et chaque colonne du panneau.
4. Comportement : part active (½ Σ|w − b|), rotation, secteurs les plus surpondérés.
5. Meilleurs et pires mois, avec le contexte (rendement et volatilité du S&P).

Usage : python scripts/analyse_decisions.py [variante=m_d32_lin50]
Sortie : resultats/verification/analyse_decisions_<variante>.md
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from ig.scoreur import agreger  # noqa: E402
from ablation_sources import VARIANTES  # noqa: E402

EXPOS = ["taille", "beta_12m", "mom_12_1", "mom_1", "bm", "vol_12m", "idio_12m", "liquidite",
         "retournement_secteur_1m", "saisonnalite_meme_mois"]


def poids(p, a, note):
    d = p.dispo[a] & np.isfinite(p.ret[a])
    lg = np.where(d, np.log(np.maximum(p.w_idx[a], 1e-12)) + np.nan_to_num(note), -np.inf)
    w = np.exp(lg - lg.max())
    w /= w.sum()
    b = np.where(d, p.w_idx[a], 0.0)
    return w, b / b.sum(), d


def main():
    from ig.donnees.panneau import Panneau
    nom = sys.argv[1] if len(sys.argv) > 1 else "m_d32_lin50"
    cfg = charger_config()
    exclues = list(cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
    p = Panneau(sans=sorted(set(exclues) | set(VARIANTES.get(nom, []))), leger=True)
    fs = sorted(glob.glob(chemin("resultats", "verification", "ablation_notes", nom + "_g*.npz")))
    z = [np.load(f) for f in fs]
    mois = z[0]["mois"]
    brut = np.full((len(z), p.M, p.N), np.nan, np.float32)
    for g, x in enumerate(z):
        brut[g, mois] = x["notes"]
    note = agreger(brut, p.dispo)[0]
    cols = list(p.meta["colonnes"])
    sec_all = p.secteur[..., 0] if p.secteur.ndim == 3 else p.secteur
    ctxn = list(p.meta.get("ctx", []))
    lignes, expo_l, pilotes, sur = [], [], {c: [] for c in cols}, {}
    w_prec = None
    for k, a in enumerate(mois):
        w, b, d = poids(p, a, note[a])
        r = np.nan_to_num(p.ret[a])
        sec = sec_all[a]
        Rb = (b * r).sum()
        alloc = select = 0.0
        for s in np.unique(sec[d]):
            m_ = d & (sec == s)
            W, B = w[m_].sum(), b[m_].sum()
            Rsb = (b[m_] * r[m_]).sum() / B if B > 0 else 0.0
            Rsw = (w[m_] * r[m_]).sum() / W if W > 0 else 0.0
            alloc += (W - B) * (Rsb - Rb)
            select += W * (Rsw - Rsb)
            sur.setdefault(int(s), []).append(W - B)
        consec = k > 0 and a == mois[k - 1] + 1
        rot = 0.5 * np.abs(w - w_prec).sum() if (w_prec is not None and consec) else np.nan
        frais = float((np.abs(w - w_prec) * p.spread[a]).sum()) if (w_prec is not None and consec) else 0.0
        lignes.append({"mois": str(p.mois[a]), "excedent": (w * r).sum() - Rb - frais, "allocation": alloc,
                       "selection": select, "frais": frais, "part_active": 0.5 * np.abs(w - b).sum(),
                       "rotation": rot, "sp_1m": p.ctx[a, ctxn.index("sp_1m")] if "sp_1m" in ctxn else np.nan,
                       "vol_sp_1m": p.ctx[a, ctxn.index("vol_sp_1m")] if "vol_sp_1m" in ctxn else np.nan})
        ex = {}
        for c in EXPOS:
            if c in cols:
                v = p.X[a, :, cols.index(c)].astype(np.float64)
                ok = d & np.isfinite(v)
                zc = (v - v[ok].mean()) / max(v[ok].std(), 1e-9)
                ex[c] = float(((w - b)[ok] * zc[ok]).sum())
        expo_l.append(ex)
        if k % 3 == 0:                                   # un mois sur trois suffit pour les pilotes
            s_ = pd.Series(note[a][d])
            Xa = pd.DataFrame(p.X[a][d], columns=cols)
            cor = Xa.rank().corrwith(s_.rank().set_axis(Xa.index))
            for c, v in cor.items():
                if np.isfinite(v):
                    pilotes[c].append(v)
        w_prec = w
    t = pd.DataFrame(lignes)
    E = pd.DataFrame(expo_l)
    an = lambda x: 12 * np.nanmean(x)  # noqa: E731
    out = ["# Décisions de %s (%d graines combinées, %d mois, %s → %s)\n" % (nom, len(z), len(mois), t.mois.iloc[0],
                                                                         t.mois.iloc[-1])]
    out.append("## 1. D'où vient l'excédent (Brinson, %/an)\n")
    out.append("| excédent net | allocation sectorielle | sélection dans les secteurs | frais |\n|---|---|---|---|")
    out.append("| %+.2f | %+.2f | %+.2f | −%.2f |\n" % (100 * an(t.excedent), 100 * an(t.allocation), 100 * an(t.selection),
                                                         100 * an(t.frais)))
    out.append("## 2. Expositions actives moyennes (écarts-types de la caractéristique) et lien avec l'excédent\n")
    out.append("| caractéristique | exposition moyenne | corrélation exposition ↔ excédent du mois |\n|---|---|---|")
    for c in E.columns:
        out.append("| %s | %+.3f | %+.2f |" % (c, E[c].mean(), pd.Series(E[c].values).corr(t.excedent)))
    out.append("\n## 3. Ce qui pilote les notes (corrélation de rang moyenne note ↔ colonne, 15 plus fortes en valeur absolue)\n")
    pm = pd.Series({c: np.mean(v) for c, v in pilotes.items() if v}).sort_values(key=np.abs, ascending=False)
    out.append("| colonne | corrélation |\n|---|---|")
    for c, v in pm.head(15).items():
        out.append("| %s | %+.3f |" % (c, v))
    out.append("\n## 4. Comportement\n")
    out.append("- part active moyenne : %.1f %% ; rotation mensuelle moyenne : %.1f %%" % (
        100 * t.part_active.mean(), 100 * np.nanmean(t.rotation)))
    sm = pd.Series({s: np.mean(v) for s, v in sur.items()}).sort_values()
    out.append("- secteurs FF49 les plus SURpondérés en moyenne (points de poids) : " + ", ".join(
        "%d : %+.2f" % (s, 100 * v) for s, v in sm.tail(5)[::-1].items()))
    out.append("- les plus SOUSpondérés : " + ", ".join("%d : %+.2f" % (s, 100 * v) for s, v in sm.head(5).items()))
    out.append("\n## 5. Meilleurs et pires mois (excédent net, contexte)\n")
    out.append("| mois | excédent | allocation | sélection | S&P 1 mois (échelle ctx) | volatilité S&P (échelle ctx) |\n|---|---|---|---|---|---|")
    for _, r_ in pd.concat([t.nlargest(5, "excedent"), t.nsmallest(5, "excedent")]).iterrows():
        out.append("| %s | %+.2f %% | %+.2f %% | %+.2f %% | %+.2f | %.2f |" % (
            r_.mois, 100 * r_.excedent, 100 * r_.allocation, 100 * r_.selection, r_.sp_1m, r_.vol_sp_1m))
    txt = "\n".join(out)
    f = chemin("resultats", "verification", "analyse_decisions_%s.md" % nom)
    open(f, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
