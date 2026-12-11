"""Compléments gratuits repérés par la comparaison Bloomberg / OpenBB (etat_art/comparaison_bloomberg_openbb.md ; accord
de l'utilisateur, 08/12/2026). Téléchargement DIRECT (sans OpenBB), reprenable (fichier présent = pas redemandé,
telecharger_sources.obtenir journalise chaque fichier dans journal_sources.jsonl).
  cboe      : indices de volatilité quotidiens (SKEW, VVIX, VIX d'actions, VIX sectoriels/matières) → donnees/brut/cboe_vol/
  cftc      : Commitments of Traders historiques (legacy 1986+, Traders in Financial Futures 2006+) → donnees/brut/cftc/
              publiés le vendredi pour le mardi : retarder de 3 jours à l'intégration
  bls_ppi   : prix à la production par industrie (série PC) → donnees/brut/bls_ppi/ ; révisions jusqu'à 4 mois
  wiki      : pages vues mensuelles Wikipédia (2015-07 →) des sociétés de l'univers, article relié par le CIK (Wikidata
              P5531) → donnees/brut/wikipedia_vues/
  sec_ftd   : défauts de livraison (fails-to-deliver) SEC, bimensuels → donnees/brut/sec_ftd/ (1 requête/s : les
              formulaires 4 bruts utilisent le reste de la limite SEC)
NON pris : écarts ICE BofA de FRED (BAML*) : historique coupé à 3 ans par FRED (avril 2026), absent d'ALFRED.
Usage : python scripts/telecharger_complements_bloomberg.py [cboe cftc bls_ppi wiki sec_ftd]
"""
import os
import re
import sys
import time
import urllib.parse

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import telecharger_sources as t  # noqa: E402
from ig import chemin  # noqa: E402

BASE = chemin("donnees", "brut")
CBOE = ["SKEW", "VVIX", "VIX", "VIX9D", "VIX3M", "VIX6M", "VXAPL", "VXAMZ", "VXGOG", "VXIBM", "VXGS", "VXXLE", "OVX",
        "GVZ", "VXEEM", "VXEFA", "VXSLV", "VXN", "RVX", "VXD"]


def cboe():
    for s in CBOE:
        u = "https://cdn.cboe.com/api/global/us_indices/daily_prices/%s_History.csv" % s
        print(s, t.obtenir(u, os.path.join(BASE, "cboe_vol", s + ".csv"), BASE), flush=True)


def cftc():
    an = pd.Timestamp.today().year
    for a in range(1986, an + 1):
        print(a, t.obtenir("https://www.cftc.gov/files/dea/history/deacot%d.zip" % a,
                           os.path.join(BASE, "cftc", "deacot%d.zip" % a), BASE), flush=True)
    for a in range(2006, an + 1):
        print(a, t.obtenir("https://www.cftc.gov/files/dea/history/fut_fin_txt_%d.zip" % a,
                           os.path.join(BASE, "cftc", "fut_fin_txt_%d.zip" % a), BASE), flush=True)


def bls_ppi():
    page = t.S.get("https://download.bls.gov/pub/time.series/pc/", timeout=60).text
    noms = sorted(set(re.findall(r'href="/pub/time\.series/pc/(pc\.[^"]+)"', page, re.I)))
    print("%d fichiers PC" % len(noms), flush=True)
    for n in noms:
        print(n, t.obtenir("https://download.bls.gov/pub/time.series/pc/" + n, os.path.join(BASE, "bls_ppi", n), BASE),
              flush=True)
        time.sleep(1)


def articles():
    """CIK → titre de l'article Wikipédia anglais (Wikidata, P5531), une requête SPARQL."""
    q = """SELECT ?cik ?article WHERE { ?e wdt:P5531 ?cik . ?article schema:about ?e ;
           schema:isPartOf <https://en.wikipedia.org/> . }"""
    r = requests.get("https://query.wikidata.org/sparql", params={"query": q, "format": "json"},
                     headers={"User-Agent": "invest_graphe research client"}, timeout=300)
    r.raise_for_status()
    out = {}
    for b in r.json()["results"]["bindings"]:
        c = re.sub(r"\D", "", b["cik"]["value"])
        if c:
            out.setdefault(int(c), urllib.parse.unquote(b["article"]["value"].rsplit("/", 1)[-1]))
    return out


def wiki():
    dest = os.path.join(BASE, "wikipedia_vues")
    os.makedirs(dest, exist_ok=True)
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    so = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    ciks = set(u["cik"].dropna().astype(int)) | set(so["cik"].dropna().astype(int))
    fa = os.path.join(dest, "articles.csv")
    if not os.path.exists(fa):
        a = articles()
        pd.DataFrame([(c, a[c]) for c in sorted(ciks) if c in a], columns=["cik", "article"]).to_csv(fa, index=False)
        t.journal(BASE, {"url": "https://query.wikidata.org/sparql", "fichier": "wikipedia_vues/articles.csv",
                         "origine": "Wikidata P5531 (CIK) → article Wikipédia anglais ; accord utilisateur 08/12/2026"})
    art = pd.read_csv(fa)
    print("%d sociétés avec article" % len(art), flush=True)
    fin = pd.Timestamp.today().strftime("%Y%m01")
    for r in art.itertuples():
        f = os.path.join(dest, "%d.json" % r.cik)
        if os.path.exists(f):
            continue
        titre = urllib.parse.quote(r.article.replace(" ", "_"), safe="")
        x = requests.get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
                         "%s/monthly/2015070100/%s00" % (titre, fin),
                         headers={"User-Agent": "invest_graphe research client"}, timeout=60)
        if x.status_code == 200:
            open(f, "w").write(x.text)
        time.sleep(0.2)
    t.journal(BASE, {"url": "https://wikimedia.org/api/rest_v1/metrics/pageviews/", "fichier": "wikipedia_vues/*.json",
                     "elements": len([x for x in os.listdir(dest) if x.endswith(".json")]),
                     "origine": "Wikimedia REST, pages vues mensuelles 2015-07 → ; accord utilisateur 08/12/2026",
                     "usage": "attention des investisseurs (nœud entreprise) ; intégration à écrire"})


def sec_ftd():
    p = t.S.get("https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data", timeout=60).text
    liens = sorted(set(re.findall(r'href="([^"]*cnsfails[^"]*\.zip)"', p)))
    print("%d fichiers FTD" % len(liens), flush=True)
    for l in liens:
        u = l if l.startswith("http") else "https://www.sec.gov" + l
        print(os.path.basename(l), t.obtenir(u, os.path.join(BASE, "sec_ftd", os.path.basename(l)), BASE, sec=True),
              flush=True)
        time.sleep(1.0)


if __name__ == "__main__":
    for etape in (sys.argv[1:] or ["cboe", "cftc", "bls_ppi", "wiki", "sec_ftd"]):
        print("== %s" % etape, flush=True)
        try:
            globals()[etape]()
        except Exception as e:  # une source en échec n'arrête pas les suivantes
            print("ÉCHEC %s : %s" % (etape, e), flush=True)
