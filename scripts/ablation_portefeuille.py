"""Variantes SANS réentraînement (recherche internet du 09/12/2026, variantes 1 à 3), sur les notes enregistrées par
scripts/ablation_sources.py (resultats/verification/ablation_notes/<variante>_g<graine>.npz) :
1. ens_hetero : notes de PLUSIEURS variantes et graines standardisées puis moyennées (scoreur.agreger) ;
2. lisse_k : lissage temporel des notes (Gârleanu-Pedersen 2013) ; κ CHOISI sur 2010-2015 seulement (meilleur IR), puis
   jugé sur 2016-2020 contre κ = 0 sur les mêmes mois (pas de choix sur les mois jugés) ;
3. neutre_sect : paris neutres par secteur (note moins sa moyenne pondérée par l'indice dans le secteur FF49).
Critère écrit AVANT (agent de recherche) : garder si l'IR combiné ≥ 0,83 (référence sans_gnn_d32 : 0,78), IC ≥ 0,010.
Mêmes mois (entraînement ≤ 2020-12, hors stress), même portefeuille softmax, mêmes frais que l'ablation.

Usage : python scripts/ablation_portefeuille.py [base=sans_gnn_d32] [ensemble=sans_gnn_d32,sans_gnn_f120,m_mixte]
Sortie : resultats/verification/ablation_portefeuille.csv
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
from ablation_sources import mesurer, transformer_notes  # noqa: E402

KAPPAS = [0.0, 0.3, 0.5, 0.7]          # 0 inclus : ne pas lisser doit pouvoir être choisi


def resume(e, ic):
    return {"excedent_an": e.mean() * 12, "ir": e.mean() / (e.std() + 1e-12) * np.sqrt(12),
            "ic": float(np.nanmean(ic)), "mois": len(e)}


def notes_combinees(p, noms):
    briques, mois = [], None
    for nom in noms:
        for f in sorted(glob.glob(chemin("resultats", "verification", "ablation_notes", nom + "_g*.npz"))):
            z = np.load(f)
            if mois is None:
                mois = z["mois"]
            assert np.array_equal(z["mois"], mois), "variantes sur des mois différents : " + f
            b = np.full((p.M, p.N), np.nan, np.float32)
            b[mois] = z["notes"]
            briques.append(b)
    if not briques:
        raise SystemExit("aucune note enregistrée pour " + ",".join(noms))
    note, _ = agreger(np.stack(briques), p.dispo)
    return mois, note[mois], len(briques)


def main():
    from ig.donnees.panneau import Panneau
    base = sys.argv[1] if len(sys.argv) > 1 else "sans_gnn_d32"
    ens = (sys.argv[2] if len(sys.argv) > 2 else "sans_gnn_d32,sans_gnn_f120,m_mixte").split(",")
    cfg = charger_config()
    exclues = list(cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
    p = Panneau(sans=exclues, leger=True)
    lignes = []
    mois, nb, n_b = notes_combinees(p, [base])
    lignes.append({"variante": "référence %s (%d modèles)" % (base, n_b), **resume(*mesurer(p, mois, nb))})
    # 1. ensemble hétérogène
    mois_e, ne, n_e = notes_combinees(p, ens)
    lignes.append({"variante": "1 ens_hetero %s (%d modèles)" % ("+".join(ens), n_e), **resume(*mesurer(p, mois_e, ne))})
    # 3. neutralité sectorielle
    lignes.append({"variante": "3 neutre_sect (%s)" % base, **resume(*mesurer(p, mois, transformer_notes(p, mois, nb, 0, True)))})
    lignes.append({"variante": "1+3 ens_hetero neutre", **resume(*mesurer(p, mois_e, transformer_notes(p, mois_e, ne, 0, True)))})
    # 2. lissage : κ choisi sur 2010-2015, jugé sur 2016-2020
    per = np.array([str(p.mois[a]) for a in mois])
    choix = per <= "2015-12"
    juge = ~choix
    for nom_n, notes in (("référence", nb), ("ens_hetero", ne)):
        m_ = mois if nom_n == "référence" else mois_e
        sel = {}
        for k in KAPPAS:
            t = transformer_notes(p, m_, notes, k, False)
            e, ic = mesurer(p, m_[choix], t[choix])
            sel[k] = resume(e, ic)["ir"]
        k_ = max(sel, key=sel.get)
        e0, ic0 = mesurer(p, m_[juge], notes[juge])
        lignes.append({"variante": "2 lisse : %s κ=0, mois 2016-2020" % nom_n, **resume(e0, ic0)})
        t = transformer_notes(p, m_, notes, k_, False)
        lignes.append({"variante": "2 lisse : %s κ=%.1f (choisi sur 2010-2015 : IR %s), mois 2016-2020" % (
            nom_n, k_, {k: round(v, 2) for k, v in sel.items()}), **resume(*mesurer(p, m_[juge], t[juge]))})
        lignes.append({"variante": "2 lisse : %s κ=%.1f, tous les mois (indicatif)" % (nom_n, k_),
                       **resume(*mesurer(p, m_, t))})
    t = pd.DataFrame(lignes)
    t.to_csv(chemin("resultats", "verification", "ablation_portefeuille.csv"), index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
