"""Complément Tiingo (BASES_MANQUANTES §3.8) : membres encore sans série de cours après 2010-06
(absences_membres.csv, cause « aucune_serie_de_cours »).

Différence avec telecharger_tiingo.py : la requête est BORNÉE à la période d'appartenance à l'indice (startDate =
premier − 400 jours, endDate = dernier). Un fichier existant qui ne couvre pas cette période (symbole repris depuis par
un ETF ou une autre société : CA, NFX, MON…) est remplacé seulement si la requête bornée renvoie l'ancienne série.
Tiingo renvoie une liste vide quand le symbole a été réutilisé (APC, STI) : ces symboles restent sans cours.
La validation (couverture ≥ 90 %, homonymes, coupe des symboles suffixés) reste celle de ig/donnees/tiingo.py.
Offre gratuite : une requête toutes les 75 s.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees.univers import base_symbole  # noqa: E402
from telecharger_tiingo import DOSSIER, PAUSE, cle  # noqa: E402


def main():
    k = cle()
    a = pd.read_csv(chemin("donnees", "derive", "absences_membres.csv"))
    a = a[(a["cause"] == "aucune_serie_de_cours") & (a["mois"] >= "2010-06")]
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet")).set_index("symbole")
    # reprise : un symbole qui a déjà renvoyé une liste vide en requête bornée n'est pas redemandé
    vides = set()
    fj = os.path.join(DOSSIER, "journal.jsonl")
    if os.path.exists(fj):
        for ligne in open(fj):
            try:
                j = json.loads(ligne)
            except ValueError:
                continue
            if j.get("borne") and j.get("statut") == 200 and "lignes" not in j:
                vides.add(j["symbole"])
    taches = []
    for s in sorted(a["symbole"].unique()):
        if s not in u.index:
            continue
        r = u.loc[s]
        b = base_symbole(s).replace(".", "-").upper()
        if b in vides:
            continue
        f = os.path.join(DOSSIER, b + ".parquet")
        if os.path.exists(f):
            d = pd.read_parquet(f, columns=["date"])
            dd = pd.to_datetime(d["date"]).dt.tz_localize(None)
            if ((dd >= r["premier"]) & (dd <= r["dernier"])).sum() > 0.9 * (r["dernier"] - r["premier"]).days * 252 / 365:
                continue
        taches.append((s, b, r["premier"], r["dernier"], f))
    print("%d symboles à demander (~%.1f h)" % (len(taches), len(taches) * PAUSE / 3600), flush=True)
    for n, (s, b, p, d_, f) in enumerate(taches):
        r = None
        for _essai in range(6):   # coupures réseau : on réessaie au lieu de planter
            try:
                r = requests.get("https://api.tiingo.com/tiingo/daily/%s/prices" % b, timeout=60,
                                 params={"startDate": str((p - pd.Timedelta(days=400)).date()),
                                         "endDate": str(d_.date())},
                                 headers={"Authorization": "Token " + k})
                break
            except requests.RequestException as e:
                print("  %s : %s, nouvel essai dans 2 min" % (b, type(e).__name__), flush=True)
                time.sleep(120)
        if r is None:
            continue
        info = {"quand": datetime.now(timezone.utc).isoformat(), "symbole": b, "statut": r.status_code, "borne": True}
        if r.status_code == 200 and r.json():
            d = pd.DataFrame(r.json())
            d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
            d.to_parquet(f)
            info.update({"lignes": len(d), "debut": str(d["date"].min().date()), "fin": str(d["date"].max().date())})
        elif r.status_code == 429:
            print("  limite atteinte : pause d'une heure", flush=True)
            time.sleep(3600)
        with open(os.path.join(DOSSIER, "journal.jsonl"), "a") as fh:
            fh.write(json.dumps(info) + "\n")
        print("  %d/%d %s %s" % (n + 1, len(taches), s, info.get("lignes", "vide" if r.status_code == 200 else r.status_code)), flush=True)
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
