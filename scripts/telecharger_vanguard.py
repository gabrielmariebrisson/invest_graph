"""Inventaires du Vanguard 500 Index Fund (vrais poids du S&P 500), depuis 2010 → donnees/brut/vanguard500/.

Le trust « Vanguard Index Funds » (CIK 36405) dépose :
- jusqu'en 2019 : N-CSR (annuel au 31/12), N-CSRS (semestriel au 30/06) et N-Q (31/03 et 30/09), en HTML, un
  document pour tous les fonds du trust (le 500 Index Fund en est une section) ;
- depuis 2019 : NPORT-P, un dépôt XML par fonds et par trimestre : on ne garde que ceux du « 500 Index Fund ».
Les documents sont gardés bruts ; l'extraction des positions se fera à l'intégration.
Datation point-in-time : la date de DÉPÔT (filingDate), pas la date de l'inventaire (reportDate).
"""
import json
import os
import re
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402

CIK = 36405
DEST = chemin("donnees", "brut", "vanguard500")
S = requests.Session()
S.headers["User-Agent"] = charger_config()["donnees"]["user_agent_sec"]
FORMES = {"N-CSR", "N-CSRS", "N-Q", "NPORT-P"}


class _Rep:
    def __init__(self, code, contenu):
        self.status_code, self.text = code, contenu


def lire(url, total=300):
    """GET en flux avec délai TOTAL (un serveur qui envoie au compte-gouttes ne bloque plus le script)."""
    t0 = time.time()
    with S.get(url, timeout=60, stream=True) as r:
        morceaux = []
        for b in r.iter_content(1 << 16):
            morceaux.append(b)
            if time.time() - t0 > total:
                raise TimeoutError(url)
        return _Rep(r.status_code, b"".join(morceaux).decode(r.encoding or "utf-8", errors="replace"))


def depots():
    base = "https://data.sec.gov/submissions/"
    j = S.get(base + "CIK%010d.json" % CIK, timeout=60).json()
    blocs = [j["filings"]["recent"]] + [S.get(base + f["name"], timeout=60).json() for f in j["filings"].get("files", [])]
    out = []
    for b in blocs:
        for i in range(len(b["form"])):
            if b["form"][i] in FORMES and b["filingDate"][i] >= "2010-01-01":
                out.append({k: b[k][i] for k in ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument")})
        time.sleep(0.15)
    return sorted(out, key=lambda x: x["filingDate"])


# NB : pour les NPORT-P, primaryDocument pointe vers une mise en forme HTML (« xslFormNPORT-P_X01/primary_doc.xml ») ;
# le XML brut, avec <seriesName> et l'inventaire, est « primary_doc.xml » à la racine du dépôt.


def main():
    os.makedirs(DEST, exist_ok=True)
    liste = depots()
    print("%d dépôts candidats (%s)" % (len(liste), {f: sum(x["form"] == f for x in liste) for f in FORMES}), flush=True)
    garde = []
    vus_p = os.path.join(DEST, "ecartes.json")          # dépôts d'autres fonds du trust, déjà vérifiés
    vus = set(json.load(open(vus_p))) if os.path.exists(vus_p) else set()
    for x in liste:
        acc = x["accessionNumber"].replace("-", "")
        nom = "%s_%s_%s" % (x["reportDate"] or x["filingDate"], x["form"], x["primaryDocument"].split("/")[-1])
        f = os.path.join(DEST, nom)
        if os.path.exists(f):
            garde.append({**x, "fichier": nom})
            continue
        if acc in vus:
            continue
        if x["form"] == "NPORT-P":
            # identification du fonds sur les premiers 64 Ko, sans télécharger l'inventaire des autres fonds
            url0 = "https://www.sec.gov/Archives/edgar/data/%d/%s/%s" % (CIK, acc, x["primaryDocument"].split("/")[-1])
            try:
                with S.get(url0, timeout=60, stream=True) as r0:
                    debut = next(r0.iter_content(1 << 16), b"").decode("utf-8", errors="replace")
            except requests.RequestException:
                continue
            time.sleep(0.15)
            serie = re.search(r"<seriesName>([^<]+)</seriesName>", debut, re.I)
            if not serie or "500 index" not in serie.group(1).lower():
                vus.add(acc)
                json.dump(sorted(vus), open(vus_p, "w"))
                continue
        url = "https://www.sec.gov/Archives/edgar/data/%d/%s/%s" % (CIK, acc, x["primaryDocument"].split("/")[-1])
        r = None
        for essai in range(4):
            try:
                r = lire(url)
                break
            except (requests.RequestException, TimeoutError):
                time.sleep(10 * (essai + 1))
        time.sleep(0.15)
        if r is None or r.status_code != 200:
            print("  échec %s %s" % (None if r is None else r.status_code, url), flush=True)
            continue
        t = r.text
        if x["form"] == "NPORT-P":
            serie = re.search(r"<seriesName>([^<]+)</seriesName>", t, re.I)
            if not serie or "500 index" not in serie.group(1).lower():
                vus.add(acc)
                json.dump(sorted(vus), open(vus_p, "w"))
                continue
        elif "500 index fund" not in t.lower():
            vus.add(acc)
            json.dump(sorted(vus), open(vus_p, "w"))
            continue
        open(f, "w").write(t)
        garde.append({**x, "fichier": nom})
        print("  %s %s %s (%d Ko)" % (x["form"], x["reportDate"], x["filingDate"], len(t) // 1024), flush=True)
    json.dump(garde, open(os.path.join(DEST, "index.json"), "w"), indent=1)
    print("%d documents du 500 Index Fund" % len(garde), flush=True)


if __name__ == "__main__":
    main()
