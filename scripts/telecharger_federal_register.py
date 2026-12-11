"""Règles fédérales publiées, par agence et par mois (API du Federal Register, sans clé) : canal État / régulation
(plan/09 §6 « nouvelles règles » ; BASES_MANQUANTES §3.3, remplace RegData, accessible seulement par formulaire).

Pour chaque mois civil depuis 1995-01 : nombre de documents par agence pour (1) règles finales, (2) projets de règle,
(3) règles finales « significatives » (décret 12866). Datation : date de publication (connue le jour même).
Sortie : donnees/brut/federal_register/regles_mensuelles.parquet (mois, type, agence, n)
"""
import os
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

URL = "https://www.federalregister.gov/api/v1/documents/facets/agency"
TYPES = {"regle": {"conditions[type][]": "RULE"}, "projet": {"conditions[type][]": "PRORULE"},
         "significative": {"conditions[type][]": "RULE", "conditions[significant]": "1"}}


def main():
    dossier = chemin("donnees", "brut", "federal_register")
    os.makedirs(dossier, exist_ok=True)
    f = os.path.join(dossier, "regles_mensuelles.parquet")
    deja = pd.read_parquet(f) if os.path.exists(f) else pd.DataFrame(columns=["mois", "type", "agence", "n"])
    faits = set(zip(deja["mois"], deja["type"]))
    lignes = deja.to_dict("records")
    fin = pd.Timestamp.today().to_period("M") - 1
    for p in pd.period_range("1995-01", fin, freq="M"):
        for t, cond in TYPES.items():
            if (str(p), t) in faits:
                continue
            params = dict(cond)
            params["conditions[publication_date][gte]"] = str(p.start_time.date())
            params["conditions[publication_date][lte]"] = str(p.end_time.date())
            for essai in range(5):
                try:
                    r = requests.get(URL, params=params, timeout=60)
                    r.raise_for_status()
                    js = r.json()
                    break
                except (requests.RequestException, ValueError):
                    time.sleep(10 * (essai + 1))
            else:
                print("  %s %s : échec" % (p, t), flush=True)
                continue
            if not js:
                lignes.append({"mois": str(p), "type": t, "agence": "_aucune", "n": 0})
            for ag, v in js.items():
                lignes.append({"mois": str(p), "type": t, "agence": ag, "n": int(v.get("count", 0))})
            time.sleep(0.3)
        if p.month == 12:
            pd.DataFrame(lignes).to_parquet(f, index=False)
            print("  %s" % p, flush=True)
    d = pd.DataFrame(lignes)
    d.to_parquet(f, index=False)
    print("total : %d lignes, %d mois, %d agences" % (len(d), d["mois"].nunique(), d["agence"].nunique()))


if __name__ == "__main__":
    main()
