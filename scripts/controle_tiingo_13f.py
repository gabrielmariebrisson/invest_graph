"""Contrôle d'identité des séries Tiingo « valides » par les cours 13F (plan/10 E19).

ig/donnees/tiingo.charger_valides ne juge qu'une COUVERTURE (≥ 90 % des jours) : une série d'une autre société ou en
mauvaise unité passe (EP-201205 : Tiingo 0,02-0,07 $, 13F 18-29 $). Ici, même règle (b) que scripts/cours_kaggle.py :
les variations trimestrielles de la série suivent celles du cours 13F d'un CUSIP dont l'émetteur porte le nom SEC
(actuel ou ancien) du membre (≥ 4 trimestres, écart médian < 1,5 %, 85 % des trimestres à moins de 4 %), ET le niveau
du cours non ajusté des dividendes (cs) est du même ordre que le cours 13F (rapport médian entre 1/3 et 3 : attrape
les séries en mauvaise unité, que les variations seules ne voient pas).
Statuts : accord_13f | sans_accord_13f | sans_reference_13f (aucun CUSIP d'action au nom du membre avec ≥ 4 trimestres).
SIGNALEMENT SEULEMENT, aucun rejet automatique : au 08/12/2026, les 5 « sans accord » venaient tous d'un CUSIP d'une
AUTRE société au nom voisin (GGP → Simon Property, PARA → Paramount Gold, PX → Linde AG ; AABA → obligation Yahoo,
désormais exclue : seuls les CUSIP d'actions, émission numérique, sont comparés), pas d'une série fausse.
À relire à la main avec la colonne emetteur avant toute exclusion.
Sortie : donnees/derive/controle_tiingo_13f.csv (symbole, statut, cusip8, trimestres, ecart_median, rapport_niveau)
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import tiingo  # noqa: E402
from cours_kaggle import accord_13f  # noqa: E402
from fnspid_valides import meme_nom, noms_cusip, noms_membre  # noqa: E402

SORTIE = chemin("donnees", "derive", "controle_tiingo_13f.csv")


def niveau(d, ref13, cus, premier, dernier):
    """Rapport médian cours non ajusté (cs) / cours 13F aux fins de trimestre de la présence dans l'indice."""
    q = ref13.index[(ref13.index >= premier) & (ref13.index <= dernier)]
    s = d.set_index("date")["cs"].reindex(q, method="ffill", tolerance=pd.Timedelta(days=6))
    r = np.exp(ref13.loc[q, cus])
    x = (s / r).dropna()
    return float(x.median()) if len(x) else np.nan


def main():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    prix, sym2cle, _ = tiingo.charger_valides(u)
    c13 = pd.read_parquet(chemin("donnees", "derive", "cours_13f.parquet"))
    c13 = c13[(c13["cours_13f"] > 0) & (c13["n"] >= 2)]
    ref13 = np.log(c13.pivot_table(index="rdate", columns="cusip8", values="cours_13f", aggfunc="first"))
    ref13.index = pd.to_datetime(ref13.index)
    ncu = noms_cusip()
    z_sub = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    so = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    noms_sortie = {r_.symbole: (r_.nom_sec, r_.nom_wiki) for r_ in so.itertuples()}
    um = u.set_index("symbole")
    par_cle = {k: g for k, g in prix.groupby("ticker")}
    lignes = []
    for sym, cle in sorted(sym2cle.items()):
        r = um.loc[sym]
        r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
        d = par_cle[cle]
        cik = int(r["cik"]) if pd.notna(r["cik"]) else None
        noms = noms_membre(cik, z_sub, noms_sortie.get(sym, ())) if cik else \
            [x for x in noms_sortie.get(sym, ()) if isinstance(x, str)]
        cus_noms = [c for c, ns in ncu.items() if c in ref13.columns and c[6:8].isdigit()
                    and any(meme_nom(a, n) for a in ns for n in noms)]
        meilleur = None
        for c_ in cus_noms:
            ok, n_, e_ = accord_13f(d, ref13, c_, r["premier"], r["dernier"])
            if n_ < 4:
                continue
            rap = niveau(d, ref13, c_, r["premier"], r["dernier"])
            bon = ok and 1 / 3 < rap < 3
            cand = (bon, n_, -e_ if e_ == e_ else -9, c_, e_, rap)
            if meilleur is None or cand[:3] > meilleur[:3]:
                meilleur = cand
        if meilleur is None:
            lignes.append((sym, "sans_reference_13f", None, 0, np.nan, np.nan, None))
        else:
            bon, n_, _, c_, e_, rap = meilleur
            lignes.append((sym, "accord_13f" if bon else "sans_accord_13f", c_, n_, e_, rap, sorted(ncu[c_])[0]))
    t = pd.DataFrame(lignes, columns=["symbole", "statut", "cusip8", "trimestres", "ecart_median", "rapport_niveau",
                                      "emetteur"])
    t.to_csv(SORTIE, index=False)
    print(t["statut"].value_counts().to_string())
    print(t[t["statut"] == "sans_accord_13f"].to_string(index=False))


if __name__ == "__main__":
    main()
