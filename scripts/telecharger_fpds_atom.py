"""Contrats fédéraux AVANT l'exercice 2008 (plan/10 E2 / E12) par le flux ATOM public de FPDS (sans clé).

L'API USAspending (scripts/telecharger_usaspending.py) ne remonte pas avant 2007-10. Ici : actions de contrat signées
de 1999-10 à 2007-09, montant OBLIGÉ de l'action ≥ 1 M$ (filtre OBLIGATED_AMOUNT du flux ; DIFFÉRENT du filtre
USAspending, qui porte sur le montant total de l'attribution : légère rupture de niveau en 2007-10, à traiter à
l'intégration). 10 actions par page ; pages d'un mois téléchargées en parallèle (8 fils).
Champs : date de signature, montant obligé, titulaire, société mère ultime (UEI et nom, comme USAspending), agence,
département, NAICS. Datation à l'intégration : date de signature (publication FPDS sous 3 jours ouvrés).
Sortie : donnees/brut/fpds_atom/AAAA-MM.csv.gz (reprise : un mois déjà écrit n'est pas redemandé).
Usage : python scripts/telecharger_fpds_atom.py [AAAA-MM début] [AAAA-MM fin]
"""
import html
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

DOSSIER = chemin("donnees", "brut", "fpds_atom")
URL = "https://www.fpds.gov/ezsearch/FEEDS/ATOM"
FILS = 8
S = requests.Session()
S.headers["User-Agent"] = "invest_graphe research client"
S.mount("https://", HTTPAdapter(pool_maxsize=FILS + 2))

CHAMPS = {"date": r"<ns1:signedDate>([^<]*)", "obligation": r"<ns1:obligatedAmount>([^<]*)",
          "titulaire": r"<ns1:vendorName>([^<]*)", "parent_uei": r"<ns1:ultimateParentUEI>([^<]*)",
          "parent_nom": r"<ns1:ultimateParentUEIName>([^<]*)", "naics": r"<ns1:principalNAICSCode[^>]*>([^<]*)"}
AGENCE = re.compile(r'<ns1:contractingOfficeAgencyID name="([^"]*)" departmentID="[^"]*" departmentName="([^"]*)"')


def requete(debut, fin):
    return "SIGNED_DATE:[%s,%s] OBLIGATED_AMOUNT:[1000000,]" % (debut.strftime("%Y/%m/%d"), fin.strftime("%Y/%m/%d"))


def page(q, start):
    for essai in range(6):
        try:
            r = S.get(URL, params={"FEEDNAME": "PUBLIC", "q": q, "start": start}, timeout=90)
            if r.status_code == 200:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(10 * (essai + 1))
    return None


def lire(xml):
    lignes = []
    for e in xml.split("<entry>")[1:]:
        d = {k: (m.group(1) if (m := re.search(rx, e)) else None) for k, rx in CHAMPS.items()}
        a = AGENCE.search(e)
        d["agence"], d["departement"] = (html.unescape(a.group(1)), html.unescape(a.group(2))) if a else (None, None)
        lignes.append(d)
    return lignes


def un_mois(m):
    f = os.path.join(DOSSIER, "%s.csv.gz" % m)
    if os.path.exists(f):
        return "deja"
    debut = m.start_time
    q = requete(debut, m.end_time)
    x = page(q, 0)
    if x is None:
        return "echec"
    der = re.search(r'rel="last"[^>]*start=(\d+)', x)
    n_pages = int(der.group(1)) // 10 + 1 if der else 1
    lignes = lire(x)
    echecs = 0
    with ThreadPoolExecutor(FILS) as ex:
        for y in ex.map(lambda s: page(q, s), range(10, n_pages * 10, 10)):
            if y is None:
                echecs += 1
            else:
                lignes += lire(y)
    if echecs:
        print("  %s : %d pages en échec, mois non écrit (repris au prochain passage)" % (m, echecs), flush=True)
        return "echec"
    d = pd.DataFrame(lignes)
    d["obligation"] = pd.to_numeric(d["obligation"], errors="coerce")
    d.to_csv(f + ".part", index=False, compression="gzip")
    os.replace(f + ".part", f)
    print("  %s : %d actions, %.1f Md$" % (m, len(d), d["obligation"].sum() / 1e9), flush=True)
    return "ok"


def main(debut="1999-10", fin="2007-09"):
    os.makedirs(DOSSIER, exist_ok=True)
    mois = list(pd.period_range(debut, fin, freq="M"))
    for passe in range(3):
        res = [un_mois(m) for m in mois]
        manq = res.count("echec")
        print("passe %d : %d mois manquants" % (passe + 1, manq), flush=True)
        if not manq:
            break
    import json
    fichiers = sorted(x for x in os.listdir(DOSSIER) if x.endswith(".csv.gz"))
    with open(chemin("donnees", "brut", "journal_sources.jsonl"), "a") as fh:
        fh.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(), "url": URL + "?FEEDNAME=PUBLIC",
                             "fichier": "fpds_atom/AAAA-MM.csv.gz", "elements": len(fichiers),
                             "taille": sum(os.path.getsize(os.path.join(DOSSIER, x)) for x in fichiers),
                             "origine": "FPDS ATOM, actions de contrat ≥ 1 M$ obligés, %s → %s ; accord utilisateur "
                                        "08/12/2026" % (debut, fin),
                             "usage": "nœud État avant 2008 (plan/10 E2/E12) ; filtre différent d'USAspending ; "
                                      "intégration à écrire"}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
