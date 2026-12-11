"""FNSPID, nouvelles (T-16 couche 1, DEC-69, DEC-87) : une passe sur les 28 Go, SANS lire le texte des articles.

Entrées : donnees/brut/fnspid/Stock_news/All_external.csv (5,7 Go) et nasdaq_exteral_data.csv (23 Go) ; une ligne =
un article étiqueté d'un symbole (un même article apparaît une fois par symbole cité).
Sortie : donnees/derive/fnspid_articles.parquet — (jour UTC, symbole, empreinte 64 bits de l'adresse, éditeur) ;
doublons (même adresse, même symbole) retirés. Les agrégats mensuels et les co-mentions sont faits ensuite par
ig/donnees/en_main.py (attention des médias) et ig/donnees/panneau.py (arête co-mentions).
Lecture par morceaux, un seul cœur : peut tourner pendant un entraînement.
"""
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

FICHIERS = ["All_external.csv", "nasdaq_exteral_data.csv"]


def empreinte(u):
    return int.from_bytes(hashlib.blake2b(str(u).encode(), digest_size=8).digest(), "little", signed=True)


# DEC-87 : la lecture CSV se désynchronise sur un guillemet orphelin du texte des articles (3,25 M d'articles lus sur
# 13,06 M dans All_external) ; on lit donc LIGNE PAR LIGNE les débuts d'articles : [n°,] date UTC, titre, symbole,
# adresse, éditeur (le texte, sur les lignes suivantes, n'est jamais lu)
DEBUT = re.compile(rb'^(?:\d+(?:\.\d+)?,)?(\d{4}-\d{2}-\d{2}) \d{2}:\d{2}:\d{2} UTC,'
                   rb'("(?:[^"]|"")*"|[^,]*),([^,]*),([^,]*),("(?:[^"]|"")*"|[^,\r\n]*)')


def main():
    codes_s, codes_e = {}, {}                          # symbole → code, éditeur → code (mémoire : entiers seulement)
    morceaux = []
    for nom in FICHIERS:
        f = chemin("donnees", "brut", "fnspid", "Stock_news", nom)
        J, U, S_, E = [], [], [], []
        n = 0
        with open(f, "rb") as h:
            for ligne in h:
                if not ligne[:1].isdigit():
                    continue
                m = DEBUT.match(ligne)
                if m is None:
                    continue
                jour, _, sym, url, edit = m.groups()
                sym = sym.decode("latin-1").strip().upper().replace("-", ".")
                if not sym:
                    continue
                J.append(jour.decode())
                U.append(empreinte(url.decode("latin-1")) if url else empreinte(jour + sym.encode()))
                S_.append(codes_s.setdefault(sym, len(codes_s)))
                E.append(codes_e.setdefault(edit.decode("latin-1").strip('"'), len(codes_e)))
                n += 1
                if n % 2_000_000 == 0:
                    print("  %s : %d articles" % (nom, n), flush=True)
                    morceaux.append(pd.DataFrame({"jour": pd.to_datetime(J, errors="coerce"), "url": U,
                                                  "s": np.array(S_, "int32"), "e": np.array(E, "int32")}))
                    J, U, S_, E = [], [], [], []
        morceaux.append(pd.DataFrame({"jour": pd.to_datetime(J, errors="coerce"), "url": U,
                                      "s": np.array(S_, "int32"), "e": np.array(E, "int32")}))
        print("  %s : %d articles (fin)" % (nom, n), flush=True)
    a = pd.concat(morceaux, ignore_index=True).dropna(subset=["jour"]).drop_duplicates(["url", "s"])
    a = a[a["jour"] >= "1990-01-01"]
    inv_s = pd.Series(list(codes_s), index=list(codes_s.values()))
    inv_e = pd.Series(list(codes_e), index=list(codes_e.values()))
    a["symbole"] = pd.Categorical.from_codes(a.pop("s").values, categories=inv_s.sort_index().values)
    a["editeur"] = pd.Categorical.from_codes(a.pop("e").values, categories=inv_e.sort_index().values)
    a.to_parquet(chemin("donnees", "derive", "fnspid_articles.parquet"), index=False)
    print("total : %d articles-symboles, %d symboles, %s → %s" % (
        len(a), len(codes_s), a["jour"].min().date(), a["jour"].max().date()), flush=True)
    print(a.groupby(a["jour"].dt.year).size().to_string())


if __name__ == "__main__":
    main()
