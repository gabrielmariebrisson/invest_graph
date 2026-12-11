"""BLS QCEW (Quarterly Census of Employment and Wages) : fichiers annuels « singlefile », 1990 → dernière année publiée.
Emploi, établissements et salaires par secteur NAICS et par comté / État. Canal main-d'œuvre des secteurs.
Publication : l'année N paraît vers septembre N+1 (données trimestrielles ~5 mois après le trimestre) : dater par la
date de publication, jamais par la fin d'année (fuite du futur).
Un fichier à la fois, reprise : un fichier déjà présent à la bonne taille n'est pas redemandé.
Sortie : donnees/brut/qcew/<année>_annual_singlefile.zip ; une ligne par fichier dans journal_sources.jsonl.
"""
import json
import os
import sys
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

DOSSIER = chemin("donnees", "brut", "qcew")
URL = "https://data.bls.gov/cew/data/files/%d/csv/%d_annual_singlefile.zip"
ENTETE = {"User-Agent": "invest_graphe research client"}


def main(debut=1990, fin=datetime.now().year):
    os.makedirs(DOSSIER, exist_ok=True)
    for a in range(debut, fin + 1):
        url = URL % (a, a)
        f = os.path.join(DOSSIER, os.path.basename(url))
        h = requests.head(url, headers=ENTETE, timeout=60, allow_redirects=True)
        if h.status_code != 200:
            print("%d : %d (pas encore publié ?)" % (a, h.status_code), flush=True)
            continue
        taille = int(h.headers.get("content-length", 0))
        if os.path.exists(f) and os.path.getsize(f) == taille:
            print("%d : déjà là" % a, flush=True)
            continue
        print("%d : %.1f Mo…" % (a, taille / 1e6), flush=True)
        with requests.get(url, headers=ENTETE, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(f + ".part", "wb") as fh:
                for bloc in r.iter_content(1 << 20):
                    fh.write(bloc)
        if taille and os.path.getsize(f + ".part") != taille:
            raise SystemExit("%d : taille reçue %d ≠ annoncée %d" % (a, os.path.getsize(f + ".part"), taille))
        os.replace(f + ".part", f)
        with open(chemin("donnees", "brut", "journal_sources.jsonl"), "a") as fh:
            fh.write(json.dumps({
                "quand": datetime.now(timezone.utc).isoformat(), "url": url, "fichier": "qcew/" + os.path.basename(f),
                "elements": 1, "taille": os.path.getsize(f),
                "origine": "BLS QCEW, fichier annuel complet ; accord utilisateur 08/12/2026",
                "usage": "emploi et salaires par secteur NAICS (canal main-d'œuvre) ; dater par la publication "
                         "(année N ≈ septembre N+1) ; intégration à écrire (plan/10)"}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
