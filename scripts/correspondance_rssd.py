"""Banques prêteuses (CIK SEC) → holding du FR Y-9C (RSSD), par le nom (DEC-82, étape 6).

Prêteurs : liens « banque » des Notes SEC (liens_nommes) et contreparties bancaires des 8-K 1.01 / 2.03.
Noms SEC : nom actuel et anciens noms (submissions.zip). Noms Y-9C : RSSD9017. Rapprochement exact après
normalisation (ponctuation, formes juridiques, « THE », « GROUP ») ; si plusieurs RSSD portent le même nom, la plus
grande holding (actifs). Les prêteurs sans Y-9C (bourses, gérants d'actifs, foncières) restent sans nœud.
Sortie : donnees/derive/rssd_cik.csv (cik, rssd, nom_sec, nom_y9c), à relire ; journal à l'écran.
"""
import json
import os
import re
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

MOTS = r"\b(THE|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|GROUP|LTD|LLC|PLC|NA|DE|NEW)\b"


def norm(s):
    s = re.sub(r"[/\\][A-Z]{2}[/\\]", " ", str(s).upper())
    s = re.sub(r"[^A-Z0-9 ]", " ", s.replace("&", "").replace(".", ""))   # U.S. → US
    return re.sub(r"\s+", " ", re.sub(MOTS, " ", s)).strip()


def preteurs():
    ln = pd.read_parquet(chemin("donnees", "derive", "liens_nommes.parquet"))
    c8 = pd.read_parquet(chemin("donnees", "derive", "contreparties_8k.parquet"))
    return sorted(set(ln.loc[ln["type"] == "banque", "cik_cible"].dropna().astype(int))
                  | set(c8.loc[c8["banque"] == True, "cik_cible"].dropna().astype(int)))  # noqa: E712


def main():
    y = pd.read_parquet(chemin("donnees", "derive", "y9c_banques.parquet"))
    taille = y.groupby("rssd")["actifs"].max()
    noms_y = y.drop_duplicates(["rssd", "nom"])[["rssd", "nom"]]
    noms_y["cle"] = noms_y["nom"].map(norm)
    noms_y["actifs"] = noms_y["rssd"].map(taille)
    par_cle = noms_y.sort_values("actifs").drop_duplicates("cle", keep="last").set_index("cle")
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    lignes, sans = [], []
    for cik in preteurs():
        try:
            d = json.loads(z.read("CIK%010d.json" % cik))
        except KeyError:
            sans.append((cik, "absent de submissions"))
            continue
        noms = [d["name"]] + [x["name"] for x in d.get("formerNames", [])]
        trouve = next((n for n in noms if norm(n) in par_cle.index), None)
        if trouve is None:
            sans.append((cik, d["name"]))
            continue
        r = par_cle.loc[norm(trouve)]
        lignes.append((cik, int(r["rssd"]), d["name"], r["nom"]))
    out = pd.DataFrame(lignes, columns=["cik", "rssd", "nom_sec", "nom_y9c"])
    out.to_csv(chemin("donnees", "derive", "rssd_cik.csv"), index=False)
    print(out.to_string(index=False))
    print("\nsans Y-9C (%d) :" % len(sans), sans)


if __name__ == "__main__":
    main()
