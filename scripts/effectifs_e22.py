"""E22 (08/12/2026) : relecture avec les règles v4 de TOUS les 10-K depuis 2019 (texte non gardé au premier passage)
et des 10-K 2010-2020 absents d'EDGAR-CORPUS ou à section 1 vide (diagnostic E22). Une requête SEC par seconde au plus
(les formulaires 4 bruts tournent en parallèle). Sorties : donnees/derive/effectifs_10k_recents_v4.parquet et
effectifs_10k_complement_v4.parquet (les anciens fichiers ne sont remplacés qu'après vérification)."""
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import effectifs_10k as E  # noqa: E402
from ig import chemin  # noqa: E402


def accs_complement(ciks, causes_csv):
    import telecharger_10k_recents as t10
    d = pd.read_csv(causes_csv)
    d = d[d["cause"].isin(["a_10K_absent_corpus", "d_section1_vide"]) & d["dk_depose_annee"].notna()]
    voulus = {(int(r.cik), x.split(":")[1]) for r in d.itertuples() for x in str(r.dk_depose_annee).split("|")
              if x.startswith("10-K")}
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    out = set()
    for cik in {c for c, _ in voulus}:
        for b in t10.blocs_depots(z, cik):
            for i, f in enumerate(b["form"]):
                if f in ("10-K", "10-KT") and (cik, b["filingDate"][i]) in voulus:
                    out.add(b["accessionNumber"][i])
    return out


def main(causes_csv):
    from extraire_notes_liens import ciks_membres
    ciks = ciks_membres()
    pc = chemin("donnees", "derive", "effectifs_10k_complement_v4.parquet")
    acc = accs_complement(ciks, causes_csv)
    print("complément v4 : %d 10-K 2010-2020" % len(acc), flush=True)
    x = E.recents(ciks, depuis="2009-01-01", accs=acc, sortie=pc, pause=1.0, v4=True)
    x["source"] = "edgar_complement"
    x.to_parquet(pc, index=False)
    pr = chemin("donnees", "derive", "effectifs_10k_recents_v4.parquet")
    x = E.recents(ciks, depuis="2019-01-01", sortie=pr, pause=1.0, v4=True)
    x.to_parquet(pr, index=False)
    print("récents v4 : %d sociétés-années" % len(x), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
