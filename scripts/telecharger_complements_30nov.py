"""[Limite de 500 Mo levée par l'utilisateur le 08/12/2026 ; script conservé pour la provenance des fichiers.]
Téléchargements complémentaires du 30/11/2026 (accord de l'utilisateur : « télécharge d'autres choses, ne te soucie
pas de la limite du moment que tout fonctionne »). Règles : un fichier à la fois, < 500 Mo chacun, ordre d'utilité
pour la prédiction ; taille vérifiée contre l'en-tête du serveur ; archive testée ; consigné dans journal_sources.jsonl.
Aucune donnée personnelle envoyée (en-tête générique, pas de clé, pas d'e-mail).

Ordre : 1 OCDE indicateurs avancés (régime macro par pays) · 2 EIA gaz naturel · 3 EIA pétrole (stocks, prix ;
secteur énergie) · 4 RegData US 4.0 (intensité réglementaire par secteur NAICS ; la 4.1 fait 2,5 Go > 500 Mo) ·
5 EIA électricité (services aux collectivités).
"""
import json
import os
import sys
import zipfile
from datetime import datetime, timezone

import requests

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRUT = os.path.join(RACINE, "donnees", "brut")
ENTETE = {"User-Agent": "Mozilla/5.0 (research client)"}
MAX = 500 * 1024 * 1024
LISTE = [
    ("oecd/cli_mensuel.csv",
     "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI/.M.LI...AA...H?startPeriod=1990-01"
     "&format=csvfilewithlabels", "OCDE, indicateurs composites avancés (CLI) mensuels, tous pays, 1990+",
     "régime macro par pays (nœuds Région, contexte) ; publication avec retard : décaler de 2 mois"),
    ("eia/NG.zip", "https://www.eia.gov/opendata/bulk/NG.zip", "EIA, fichier global gaz naturel",
     "secteur énergie et services aux collectivités ; dater par la date de publication EIA"),
    ("eia/PET.zip", "https://www.eia.gov/opendata/bulk/PET.zip", "EIA, fichier global pétrole et liquides",
     "stocks et prix du pétrole (secteur énergie) ; dater par la date de publication EIA"),
    ("regdata/RegData-US_4-0.zip", "https://quantgov-bulk-downloads.s3.amazonaws.com/RegData-US_4-0.zip",
     "QuantGov RegData US 4.0 (CC BY 4.0), intensité réglementaire par secteur NAICS",
     "état du nœud État par secteur ; annuel, retard d'un an"),
    ("eia/ELEC.zip", "https://www.eia.gov/opendata/bulk/ELEC.zip", "EIA, fichier global électricité",
     "services aux collectivités (prix, production) ; dater par la date de publication EIA"),
]


def un(rel, url, origine, usage):
    dest = os.path.join(BRUT, rel)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("déjà là : %s" % rel, flush=True)
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".partiel"
    with requests.get(url, headers=ENTETE, stream=True, timeout=120) as r:
        r.raise_for_status()
        annonce = int(r.headers.get("Content-Length") or 0)
        if annonce > MAX:
            print("REFUS %s : %d Mo > 500 Mo" % (rel, annonce // 2 ** 20), flush=True)
            return False
        n = 0
        with open(tmp, "wb") as f:
            for bloc in r.iter_content(1 << 20):
                f.write(bloc)
                n += len(bloc)
                if n > MAX:
                    os.remove(tmp)
                    print("REFUS %s : dépasse 500 Mo en cours de route" % rel, flush=True)
                    return False
    if annonce and n != annonce:
        os.remove(tmp)
        print("ÉCHEC %s : %d octets reçus pour %d annoncés" % (rel, n, annonce), flush=True)
        return False
    if rel.endswith(".zip"):
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                os.remove(tmp)
                print("ÉCHEC %s : archive corrompue" % rel, flush=True)
                return False
            elements = len(z.namelist())
    else:
        elements = sum(1 for _ in open(tmp, encoding="utf-8", errors="ignore")) - 1
    os.replace(tmp, dest)
    with open(os.path.join(BRUT, "journal_sources.jsonl"), "a", encoding="utf-8") as j:
        j.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(), "url": url, "fichier": rel,
                            "elements": elements, "taille": n, "origine": origine + " ; accord utilisateur 30/11/2026",
                            "usage": usage + " (intégration à écrire, plan/10)"}, ensure_ascii=False) + "\n")
    print("OK %s : %.1f Mo, %d éléments" % (rel, n / 2 ** 20, elements), flush=True)
    return True


def main():
    ok = 0
    for x in LISTE:
        try:
            ok += un(*x)
        except Exception as e:                      # une source en panne n'arrête pas les autres ; dit clairement
            print("ÉCHEC %s : %s" % (x[0], e), flush=True)
    print("fini : %d / %d" % (ok, len(LISTE)), flush=True)
    sys.exit(0 if ok == len(LISTE) else 1)


if __name__ == "__main__":
    main()
