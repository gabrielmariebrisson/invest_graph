"""Tableau final du choix des scoreurs (étape 1, 10/12/2026) : pour chaque variante, ses graines COMBINÉES
(scoreur.agreger) et des mesures de GÉNÉRALISATION (demande de l'utilisateur : l'IR seul ne suffit pas) :
- excédent net, IR, IC sur tous les mois notés (entraînement ≤ 2020-12, hors stress, walk-forward) ;
- contrôle négatif : notes mélangées entre titres (10 tirages) → IR et IC du hasard ;
- sous-périodes 2013-2016 / 2017-2020 et régimes (volatilité du S&P sur 1 mois ≥ ou < médiane) : IR combiné ;
- IC sur les entrées récentes dans l'indice (< 24 mois de présence) ;
- dispersion entre graines : écart-type de l'IR des graines seules (standardisées).
Les notes viennent de resultats/verification/ablation_notes et des dossiers rapatriés du cloud
(resultats/verification/cloud_*/ablation_notes) ; une graine présente deux fois : la plus récente est gardée.
Aucun mois de validation ni de test n'est lu.

Usage : python scripts/tableau_final.py [variantes séparées par des virgules ; défaut : les 6 de l'entraînement du 10/12]
Sortie : resultats/verification/tableau_final.csv et .md
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from ig.scoreur import agreger  # noqa: E402
from ablation_sources import mesurer  # noqa: E402

DEFAUT = ["m_d32_lin50_sans_voisins", "m_d32_lin50", "sans_gnn_d32", "m_d32_sans_voisins", "m_d32_lin50_decroiss",
          "m_gnn_d32_lin50"]


def fichiers_notes(nom):
    """{graine: fichier le plus récent} sur le Mac et dans les dossiers rapatriés du cloud."""
    motifs = [chemin("resultats", "verification", "ablation_notes", nom + "_g*.npz"),
              chemin("resultats", "verification", "cloud_*", "ablation_notes", nom + "_g*.npz")]
    par_graine = {}
    for m in motifs:
        for f in glob.glob(m):
            g = re.search(r"_g(\d+)\.npz$", f)
            if g is None or not os.path.basename(f).startswith(nom + "_g"):
                continue
            k = int(g.group(1))
            if k not in par_graine or os.path.getmtime(f) > os.path.getmtime(par_graine[k]):
                par_graine[k] = f
    return par_graine


def stats(e, ic):
    return e.mean() * 12, e.mean() / (e.std() + 1e-12) * np.sqrt(12), float(np.nanmean(ic))


def main():
    from ig.donnees.panneau import Panneau
    noms = sys.argv[1].split(",") if len(sys.argv) > 1 else DEFAUT
    cfg = charger_config()
    p = Panneau(sans=list(cfg.get("entrainement_variantes", {}).get("sources_exclues") or []), leger=True)
    rng = np.random.default_rng(0)
    recents = np.cumsum(p.dispo, 0) < 24
    ctxn = list(p.meta.get("ctx", []))
    lignes = []
    for nom in noms:
        fs = fichiers_notes(nom)
        if not fs:
            print("%s : aucune note" % nom)
            continue
        z = [np.load(fs[k]) for k in sorted(fs)]
        mois = z[0]["mois"]
        if not all(np.array_equal(x["mois"], mois) for x in z):
            print("%s : graines sur des mois différents, ignorée" % nom)
            continue
        brut = np.full((len(z), p.M, p.N), np.nan, np.float32)
        for g, x in enumerate(z):
            brut[g, mois] = x["notes"]
        note = agreger(brut, p.dispo)[0]
        ex, ir, ic = stats(*mesurer(p, mois, note[mois]))
        # dispersion entre graines (chaque graine standardisée comme dans la combinaison)
        ir_g = [stats(*mesurer(p, mois, agreger(brut[g:g + 1], p.dispo)[0][mois]))[1] for g in range(len(z))]
        # contrôle négatif
        h_ir, h_ic = [], []
        for _ in range(10):
            nm = note[mois].copy()
            for k, a in enumerate(mois):
                d = np.where(p.dispo[a] & np.isfinite(nm[k]))[0]
                nm[k, d] = nm[k, rng.permutation(d)]
            _, i_, c_ = stats(*mesurer(p, mois, nm))
            h_ir.append(i_)
            h_ic.append(c_)
        # sous-périodes et régimes
        per = np.array([str(p.mois[a]) for a in mois])
        vol = p.ctx[mois, ctxn.index("vol_sp_1m")] if "vol_sp_1m" in ctxn else np.zeros(len(mois))
        tranches = {"ir_2013_2016": per <= "2016-12", "ir_2017_2020": per > "2016-12",
                    "ir_marche_agite": vol >= np.median(vol), "ir_marche_calme": vol < np.median(vol)}
        sous = {k: stats(*mesurer(p, mois[m_], note[mois[m_]]))[1] for k, m_ in tranches.items()}
        # IC sur les entrées récentes
        ics = []
        for a in mois:
            d = p.dispo[a] & np.isfinite(p.ret[a]) & np.isfinite(note[a]) & recents[a]
            if d.sum() >= 15:
                ics.append(pd.Series(note[a][d]).corr(pd.Series(p.ret[a][d]), method="spearman"))
        lignes.append({"variante": nom, "graines": len(z), "excedent_an": ex, "ir": ir, "ic": ic,
                       "ir_hasard": np.mean(h_ir), "ir_hasard_sd": np.std(h_ir), "ic_hasard": np.mean(h_ic),
                       **sous, "ic_entrees_recentes": float(np.nanmean(ics)),
                       "ir_graine_moyen": float(np.mean(ir_g)), "ir_graine_sd": float(np.std(ir_g)),
                       "ir_graine_min": float(np.min(ir_g))})
        print("%-26s %2d graines : excédent %+.2f %%/an, IR %.2f, IC %.4f" % (nom, len(z), 100 * ex, ir, ic), flush=True)
    t = pd.DataFrame(lignes).sort_values("ir", ascending=False)
    t.to_csv(chemin("resultats", "verification", "tableau_final.csv"), index=False)
    md = ["# Tableau final du choix des scoreurs (graines combinées, walk-forward 2013-2020, net de frais)\n",
          "| variante | graines | excédent/an | IR | IC | IR hasard | IR 2013-16 | IR 2017-20 | IR agité | IR calme | "
          "IC entrées récentes | IR par graine (moy ± sd, min) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        md.append("| %s | %d | %+.2f %% | %.2f | %.4f | %.2f ± %.2f | %.2f | %.2f | %.2f | %.2f | %.4f | %.2f ± %.2f, %.2f |" % (
            r.variante, r.graines, 100 * r.excedent_an, r.ir, r.ic, r.ir_hasard, r.ir_hasard_sd, r.ir_2013_2016,
            r.ir_2017_2020, r.ir_marche_agite, r.ir_marche_calme, r.ic_entrees_recentes, r.ir_graine_moyen,
            r.ir_graine_sd, r.ir_graine_min))
    open(chemin("resultats", "verification", "tableau_final.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
