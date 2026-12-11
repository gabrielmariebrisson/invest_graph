"""Communiqués de S&P Dow Jones Indices sur les changements du S&P 500 (dates d'ANNONCE) → donnees/brut/sp_communiques/.

L'archive https://press.spglobal.com/index.php?s=2429 se pagine par 100 (paramètre o). On garde les communiqués
dont l'adresse mentionne le S&P 500 (« Set to Join S&P 500 », « … S&P 500 … »), depuis 2010. Chaque communiqué donne
la date d'annonce (dans l'adresse) et la date d'effet (dans le texte : « effective prior to the open of trading on … »).
"""
import json
import os
import re
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

DEST = chemin("donnees", "brut", "sp_communiques")
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) invest_graphe-recherche"
LIEN = re.compile(r'href="(https://press\.spglobal\.com/(\d{4}-\d{2}-\d{2})-[^"?#]+)"')


def main():
    os.makedirs(DEST, exist_ok=True)
    liens, o, vides = {}, 0, 0
    while True:
        t = S.get("https://press.spglobal.com/index.php", params={"s": 2429, "l": 100, "o": o}, timeout=60).text
        page = LIEN.findall(t)
        if not page:
            vides += 1
            if vides >= 2:
                break
        dates = [d for _, d in page]
        for u, d in page:
            if "S-P-500" in u and d >= "2010-01-01":
                liens[u] = d
        print("  page o=%d : %d liens, plus ancien %s, %d retenus au total" % (
            o, len(page), min(dates) if dates else "-", len(liens)), flush=True)
        if dates and min(dates) < "2010-01-01":
            break
        o += 100
        time.sleep(0.5)
    for u, _d in sorted(liens.items(), key=lambda x: x[1]):
        f = os.path.join(DEST, u.rsplit("/", 1)[-1][:180] + ".html")
        if os.path.exists(f):
            continue
        r = S.get(u, timeout=60)
        if r.status_code == 200:
            open(f, "w").write(r.text)
        time.sleep(0.5)
    json.dump(sorted(liens.items(), key=lambda x: x[1]), open(os.path.join(DEST, "index.json"), "w"), indent=1)
    print("%d communiqués sur le S&P 500 depuis 2010" % len(liens), flush=True)


if __name__ == "__main__":
    main()
