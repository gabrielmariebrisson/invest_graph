"""Audit d'identité des séries de cours du panneau (29/11/2026) : une série peut porter l'historique d'une AUTRE
société (Yahoo range Dow Chemical sous « DD », Tyco sous « JCI » ; symbole réutilisé après un rachat).

Pour chaque entité et chaque trimestre où elle est membre (mois ≤ fin de la validation : la période de test n'est pas
lue), on compare la variation trimestrielle de son cours dans le panneau (somme des log-rendements mensuels du
panneau) à celle du cours 13F (donnees/derive/cours_13f.parquet, médiane des gérants) :
  - des CUSIP dont l'émetteur porte le nom SEC actuel ou ancien de l'entité (règle de scripts/fnspid_valides.py) ;
  - de TOUS les CUSIP, pour repérer la société que la série suit réellement quand ce n'est pas la bonne.
Statut : « ok » (un CUSIP du bon nom suit la série : écart médian < 2 %, 80 % des trimestres à moins de 5 %) ;
« sans_reference » (aucun CUSIP du bon nom avec ≥ 4 trimestres communs) ; « suspect » (des CUSIP du bon nom
existent mais aucun ne suit la série) — détail : CUSIP qui la suit le mieux et son émetteur.
Les rendements du panneau incluent les dividendes, pas le cours 13F : l'écart constant (biais médian) est retiré ;
les trimestres de split (saut du cours 13F nominal ≥ 40 %) sont écartés.
Sortie : resultats/verification/audit_identite_cours.csv
"""
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from fnspid_valides import meme_nom, noms_cusip, noms_membre  # noqa: E402


def main():
    meta = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
    z = np.load(chemin("donnees", "derive", "panneau.npz"))
    ret, D = z["ret"], z["dispo"].astype(bool)
    mois = pd.PeriodIndex(meta["mois"], freq="M")
    fin = pd.Period(meta.get("fin_autorisee", "2022-12"), "M")
    tick = meta["tickers"]
    # rendement du mois de décision a = mois a + 1 ; trimestre civil du mois de rendement
    mret = mois + 1
    trim = pd.PeriodIndex(mret, freq="Q")
    c13 = pd.read_parquet(chemin("donnees", "derive", "cours_13f.parquet"))
    c13 = c13[(c13["cours_13f"] > 0) & (c13["n"] >= 2)]
    c13["q"] = pd.PeriodIndex(pd.to_datetime(c13["rdate"]), freq="Q")
    ref = np.log(c13.pivot_table(index="q", columns="cusip8", values="cours_13f", aggfunc="first")).diff()
    ncu = noms_cusip()
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet")).dropna(subset=["cik"])
    cik_de = dict(zip(u["symbole"], u["cik"].astype(int)))
    so = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    cik_de.update({k: int(v) for k, v in zip(so["symbole"], so["cik"]) if pd.notna(v)})
    noms_sortie = {r_.symbole: (r_.nom_sec, r_.nom_wiki) for r_ in so.itertuples()}
    z_sub = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    lignes = []
    for i, t in enumerate(tick):
        ok_m = D[:, i] & np.isfinite(ret[:, i]) & (mret <= fin)
        if ok_m.sum() < 12:
            continue
        s = pd.Series(np.log1p(ret[ok_m, i]), index=trim[ok_m])
        nb = s.groupby(level=0).size()
        sq = s.groupby(level=0).sum()[nb == 3]                  # trimestres complets seulement
        if len(sq) < 4:
            continue
        sym = re.sub(r"^[TFK]:", "", t)
        cik = cik_de.get(sym) or cik_de.get(re.sub(r"-\d{6}$", "", sym))
        noms = noms_membre(cik, z_sub, noms_sortie.get(sym, ())) if cik else \
            [x for x in noms_sortie.get(sym, ()) if isinstance(x, str)]
        noms = [n for n in noms if n]
        r_ = ref.reindex(sq.index)
        e = r_.sub(sq, axis=0)
        # split : le cours 13F (nominal) saute d'un rapport de split, pas nos rendements → trimestre écarté
        e = e.where(e.abs() < np.log(1.4))
        n_ = e.notna().sum()
        e = e.loc[:, n_ >= 4]
        # dividende : nos rendements l'incluent, pas le cours 13F → écart constant retiré (biais médian du titre)
        e = (e - e.median()).abs()
        if e.shape[1] == 0:
            lignes.append((t, len(sq), "sans_reference", "", "", np.nan, ""))
            continue
        med = e.median()
        part = (e < np.log(1.05)).sum() / e.notna().sum()
        suit = (med < np.log(1.02)) & (part >= 0.8)
        bons_noms = [c for c in e.columns if any(meme_nom(a, n) for a in ncu.get(c, []) for n in noms)] if noms else []
        if any(suit.get(c, False) for c in bons_noms):
            c_ = min((c for c in bons_noms if suit.get(c, False)), key=lambda c: med[c])
            lignes.append((t, len(sq), "ok", c_, "; ".join(ncu.get(c_, [])[:1]), float(med[c_]), ""))
        elif bons_noms:
            meilleur = med[suit[suit].index].idxmin() if suit.any() else med.idxmin()
            lignes.append((t, len(sq), "suspect", ",".join(bons_noms[:3]), "; ".join(noms[:2]), float(med[meilleur]),
                           "%s (%s)" % (meilleur, "; ".join(ncu.get(meilleur, ["émetteur inconnu"])[:1]))))
        else:
            lignes.append((t, len(sq), "sans_reference", "", "; ".join(noms[:1]), np.nan, ""))
    d = pd.DataFrame(lignes, columns=["entite", "trimestres", "statut", "cusip", "nom", "ecart_median", "suit_plutot"])
    d.to_csv(chemin("resultats", "verification", "audit_identite_cours.csv"), index=False)
    print(d["statut"].value_counts().to_string())
    print(d[d["statut"] == "suspect"].to_string(index=False))


if __name__ == "__main__":
    main()
