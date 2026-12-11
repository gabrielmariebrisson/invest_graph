"""Contrats fédéraux (USAspending.gov, API publique, sans clé) pour le nœud État (plan/09 §3.1, §6 ; BASES_MANQUANTES §3.3).

Un téléchargement par trimestre civil, 2007-10 → dernier trimestre clos : transactions des contrats (types A, B, C, D)
dont le montant total de l'attribution est ≥ 1 M$ (≈ 80 000 transactions par trimestre, l'essentiel des dollars ;
limite de l'API : 500 000 lignes). Colonnes : date de l'action, obligation, bénéficiaire et société mère (UEI et
nom, tels qu'enregistrés à l'action : Sikorsky en 2010 → United Technologies, pas Lockheed), agence, NAICS.
Biais connu : le filtre ≥ 1 M$ porte sur le montant total ACTUEL de l'attribution (quelques petites attributions
grossies plus tard sont incluses dès leur début) ; sans effet sur les dates.
Sortie : donnees/brut/usaspending/AAAA_Tn.zip (~1,5 Mo chacun) et donnees/derive/usaspending_trimestres.parquet
(trimestre, parent_uei, parent_nom, defense, obligation, n).
"""
import io
import os
import sys
import time
import zipfile

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

API = "https://api.usaspending.gov/api/v2/download/"
COLS = ["action_date", "federal_action_obligation", "recipient_name", "recipient_uei", "recipient_parent_name",
        "recipient_parent_uei", "awarding_agency_name", "naics_code"]
DOSSIER = chemin("donnees", "brut", "usaspending")


def un_trimestre(debut, fin, f):
    if os.path.exists(f) and os.path.getsize(f) > 1000:
        return True
    for essai in range(3):
        try:
            r = requests.post(API + "transactions/", timeout=120, json={
                "filters": {"time_period": [{"start_date": debut, "end_date": fin}],
                            "award_type_codes": ["A", "B", "C", "D"], "award_amounts": [{"lower_bound": 1000000}]},
                "columns": COLS, "file_format": "csv"}).json()
            nom = r["file_name"]
            for _ in range(240):
                time.sleep(15)
                s = requests.get(API + "status", params={"file_name": nom}, timeout=60).json()
                if s["status"] in ("finished", "failed"):
                    break
            if s["status"] != "finished":
                raise RuntimeError(s.get("message"))
            z = requests.get(s["file_url"], timeout=600)
            z.raise_for_status()
            open(f, "wb").write(z.content)
            print("  %s : %s lignes" % (os.path.basename(f), s.get("total_rows")), flush=True)
            return True
        except Exception as e:  # réseau ou file d'attente : nouvel essai
            print("  %s : essai %d, %s" % (debut, essai + 1, e), flush=True)
            time.sleep(60)
    return False


def agreger():
    lignes = []
    for f in sorted(os.listdir(DOSSIER)):
        if not f.endswith(".zip") or "_T" not in f:
            continue
        z = zipfile.ZipFile(os.path.join(DOSSIER, f))
        for n in z.namelist():
            if "PrimeTransactions" not in n:
                continue
            d = pd.read_csv(io.BytesIO(z.read(n)), usecols=COLS, dtype=str)
            d["obligation"] = pd.to_numeric(d["federal_action_obligation"], errors="coerce").fillna(0.0)
            d["defense"] = d["awarding_agency_name"].fillna("").str.contains("Defense", case=False)
            d["parent_uei"] = d["recipient_parent_uei"].fillna(d["recipient_uei"])
            d["parent_nom"] = d["recipient_parent_name"].fillna(d["recipient_name"])
            d["trimestre"] = f[:7]
            g = d.groupby(["trimestre", "parent_uei", "parent_nom", "defense"])["obligation"].agg(["sum", "size"])
            lignes.append(g.reset_index().rename(columns={"sum": "obligation", "size": "n"}))
    out = pd.concat(lignes, ignore_index=True)
    out.to_parquet(chemin("donnees", "derive", "usaspending_trimestres.parquet"), index=False)
    print("agrégé : %d lignes, %d trimestres, %.0f Md$" % (len(out), out["trimestre"].nunique(),
                                                          out["obligation"].sum() / 1e9), flush=True)


def main():
    os.makedirs(DOSSIER, exist_ok=True)
    fin_max = pd.Timestamp.today().to_period("Q") - 1
    for passe in range(6):                    # coupures réseau : on repasse sur les trimestres manquants
        from concurrent.futures import ThreadPoolExecutor
        args = [(str(p.start_time.date()), str(p.end_time.date()), os.path.join(DOSSIER, "%d_T%d.zip" % (p.year, p.quarter)))
                for p in pd.period_range("2007Q4", fin_max, freq="Q")]
        with ThreadPoolExecutor(3) as ex:                    # 3 demandes en file à la fois (API publique)
            manquants = sum(not ok for ok in ex.map(lambda x: un_trimestre(*x), args))
        print("passe %d : %d trimestres manquants" % (passe + 1, manquants), flush=True)
        if not manquants:
            break
        time.sleep(600)
    agreger()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "agreger":
        agreger()
    else:
        main()
