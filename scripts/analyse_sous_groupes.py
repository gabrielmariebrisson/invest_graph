"""Le GNN est-il meilleur sur les cas difficiles ? (question de l'utilisateur du 09/12/2026 : « j'ai peur que le GNN
soit meilleur pour les cas qu'il n'a pas vus »). Compare deux variantes (graines combinées, scoreur.agreger) à partir
des notes enregistrées par scripts/ablation_sources.py, sur les MÊMES mois (entraînement ≤ 2020-12, hors stress) :

- par ENTREPRISE (IC de rang et écart haut-bas des tiers, dans le sous-groupe, mois par mois) :
  entrées récentes dans l'indice (< 24 mois de présence), données manquantes élevées (tiers le plus vide du panneau
  brut), avec liens nommés (clients ou fournisseurs) / sans ;
- par MOIS (portefeuille complet : excédent, IR, IC) : volatilité du marché haute / basse (médiane de la volatilité
  réalisée du S&P sur 1 mois, connue à la décision), début 2013-2016 / fin 2017-2020.
Aucun mois de validation ni de test n'est lu.

Usage : python scripts/analyse_sous_groupes.py [A=m_gnn_d32_lin50] [B=m_d32_lin50]
Sortie : resultats/verification/analyse_sous_groupes.csv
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
from ablation_sources import VARIANTES, mesurer  # noqa: E402


def notes(p, nom):
    fs = sorted(glob.glob(chemin("resultats", "verification", "ablation_notes", nom + "_g*.npz")))
    if not fs:
        raise SystemExit("aucune note pour " + nom)
    z = [np.load(f) for f in fs]
    mois = z[0]["mois"]
    b = np.full((len(z), p.M, p.N), np.nan, np.float32)
    for g, x in enumerate(z):
        b[g, mois] = x["notes"]
    return mois, agreger(b, p.dispo)[0], len(z)


def ic_groupe(p, mois, note, groupe):
    """IC de rang moyen et écart moyen (tiers haut − tiers bas) des rendements, dans le groupe, mois par mois."""
    ics, ecarts, n = [], [], []
    for a in mois:
        d = p.dispo[a] & np.isfinite(p.ret[a]) & np.isfinite(note[a]) & groupe[a]
        if d.sum() < 15:
            continue
        s, r = pd.Series(note[a][d]), pd.Series(p.ret[a][d])
        ics.append(s.corr(r, method="spearman"))
        q = s.rank(pct=True)
        ecarts.append(r[q > 2 / 3].mean() - r[q <= 1 / 3].mean())
        n.append(int(d.sum()))
    ics = np.array(ics)
    return {"ic": float(np.nanmean(ics)), "ic_t": float(np.nanmean(ics) / (np.nanstd(ics) / np.sqrt(len(ics)) + 1e-12)),
            "ecart_tiers_an": float(np.nanmean(ecarts) * 12), "mois": len(ics), "titres_moyens": float(np.mean(n or [0]))}


def main():
    from ig.donnees.panneau import Panneau
    A = sys.argv[1] if len(sys.argv) > 1 else "m_gnn_d32_lin50"
    B = sys.argv[2] if len(sys.argv) > 2 else "m_d32_lin50"
    cfg = charger_config()
    exclues = list(cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
    assert VARIANTES.get(A, []) == VARIANTES.get(B, []) == [], "les deux variantes doivent utiliser le même panneau"
    p = Panneau(sans=exclues, leger=True)
    mA, nA, gA = notes(p, A)
    mB, nB, gB = notes(p, B)
    assert np.array_equal(mA, mB), "mois différents"
    mois = mA
    # ---- groupes d'entreprises (connus à la décision)
    presence = np.cumsum(p.dispo, 0)
    recents = presence < 24
    rel = list(p.meta.get("relations", []))
    nommes = np.zeros((p.M, p.N), bool)
    for r_ in ("clients", "fournisseurs"):
        if r_ in rel:
            nommes |= (p.voisins[:, :, rel.index(r_), :] >= 0).any(-1)
    zb = np.load(chemin("donnees", "derive", "panneau_brut.npz"), mmap_mode="r")["Xb"]
    manque = np.zeros((p.M, p.N), np.float32)
    for a in mois:
        manque[a] = np.isnan(zb[a]).mean(-1)
    vide = np.zeros((p.M, p.N), bool)
    for a in mois:
        d = p.dispo[a]
        if d.sum():
            vide[a] = d & (manque[a] >= np.quantile(manque[a][d], 2 / 3))
    tous = np.ones((p.M, p.N), bool)
    groupes = {"tous les titres": tous, "entrées récentes (< 24 mois)": recents,
               "données manquantes élevées (tiers le plus vide)": vide,
               "avec liens nommés (clients/fournisseurs)": nommes, "sans liens nommés": ~nommes}
    lignes = []
    for g, m_ in groupes.items():
        for nom, note in ((A, nA), (B, nB)):
            lignes.append({"analyse": "entreprises : " + g, "variante": nom, **ic_groupe(p, mois, note, m_)})
    # ---- groupes de mois
    ctx_noms = list(p.meta.get("ctx", []))
    vcol = next((k for k, c in enumerate(ctx_noms) if c.startswith("vol") or "vix" in c), None)
    vol = p.ctx[mois, vcol] if vcol is not None else np.zeros(len(mois))
    haut = vol >= np.median(vol)
    per = np.array([str(p.mois[a]) for a in mois])
    tranches = {"tous les mois": np.ones(len(mois), bool),
                "marché agité (%s ≥ médiane)" % (ctx_noms[vcol] if vcol is not None else "?"): haut,
                "marché calme": ~haut, "début 2013-2016": per <= "2016-12", "fin 2017-2020": per > "2016-12"}
    for t, m_ in tranches.items():
        for nom, note in ((A, nA), (B, nB)):
            e, ic = mesurer(p, mois[m_], note[mois[m_]])
            lignes.append({"analyse": "mois : " + t, "variante": nom, "excedent_an": e.mean() * 12,
                           "ir": e.mean() / (e.std() + 1e-12) * np.sqrt(12), "ic": float(np.nanmean(ic)),
                           "mois": int(m_.sum())})
    t = pd.DataFrame(lignes)
    t.to_csv(chemin("resultats", "verification", "analyse_sous_groupes.csv"), index=False)
    print("A = %s (%d graines), B = %s (%d graines)" % (A, gA, B, gB))
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
