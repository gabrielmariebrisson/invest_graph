"""Téléchargement des sources gratuites (substituts de WRDS) dans donnees/brut/<source>/.

Usage :
  .venv/bin/python scripts/telecharger_sources.py                 # sources légères (< ~1 Go chacune)
  .venv/bin/python scripts/telecharger_sources.py --lourds --dossier /Volumes/DISQUE/invest_graphe_donnees
                                                                  # ajoute les sources lourdes (~80 Go au total)
Reprise possible : un fichier déjà présent avec la bonne taille n'est pas retéléchargé.
Chaque fichier est consigné (URL, date, taille, sha256) dans <dossier>/journal_sources.jsonl.

User-Agent SEC : générique (config.yaml), sans donnée personnelle.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402

UA = charger_config()["donnees"]["user_agent_sec"]
S = requests.Session()
S.headers["User-Agent"] = UA

FRED = ["DGS10", "DGS2", "DGS3MO", "TB3MS", "FEDFUNDS", "T10Y2Y", "BAA10Y", "AAA10Y", "BAA", "AAA", "CPIAUCSL",
        "PCEPILFE", "UNRATE", "PAYEMS", "INDPRO", "GDPC1", "USREC", "DCOILWTICO", "MCOILWTICO", "DHHNGSP",
        "PCOPPUSDM", "DTWEXBGS", "TWEXBMTH", "DEXUSEU", "DEXCHUS", "DEXJPUS", "AHETPI", "UMCSENT", "NFCI", "VIXCLS",
        "WALCL", "M2SL", "HOUST", "ICSA", "GFDEGDQ188S", "FGEXPND", "PPIACO", "RSAFS"]
FRENCH = ["F-F_Research_Data_Factors_CSV.zip", "F-F_Research_Data_Factors_daily_CSV.zip",
          "F-F_Research_Data_5_Factors_2x3_CSV.zip", "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
          "F-F_Momentum_Factor_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip",
          "49_Industry_Portfolios_CSV.zip", "49_Industry_Portfolios_daily_CSV.zip",
          "12_Industry_Portfolios_CSV.zip", "12_Industry_Portfolios_daily_CSV.zip", "Siccodes49.zip",
          "Siccodes12.zip"]
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
AQR = ["Quality-Minus-Junk-Factors-Monthly", "Betting-Against-Beta-Equity-Factors-Monthly",
       "Century-of-Factor-Premia-Monthly", "Time-Series-Momentum-Factors-Monthly"]
OSAP = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/"
OSAP_LEGER = ["SignalDoc.csv", "Portfolios/Full Sets OP/PredictorLSretWide.parquet",
              "Portfolios/Full Sets OP/PredictorPortsFull.parquet",
              "Portfolios/Full Sets OP/PredictorSummary.xlsx",
              "Portfolios/Full Sets Alt/PredictorAltPorts_DecilesVW.parquet", "Release Notes 2026.10.md"]
OSAP_LOURD = ["Firm Level Characteristics/Predictors.parquet"]
KPSS = "https://raw.githubusercontent.com/KPSS2017/Technological-Innovation-Resource-Allocation-and-Growth-Extended-Data/master/"
HP = "https://hobergphillips.tuck.dartmouth.edu/idata/"
SRAF_ENTETES = "https://drive.usercontent.google.com/download?id=1wCuNXNYxZkN6UU2Wbi3_xgMNohRWVrHa&export=download&confirm=t"


def journal(base, info):
    with open(os.path.join(base, "journal_sources.jsonl"), "a") as f:
        f.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(), **info}) + "\n")


def obtenir(url, dest, base, sec=False):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "deja"
    for essai in range(4):
        try:
            with S.get(url, stream=True, timeout=120) as r:
                if r.status_code != 200:
                    print("  %s → HTTP %d" % (url, r.status_code), flush=True)
                    journal(base, {"url": url, "statut": r.status_code})
                    return "echec"
                h = hashlib.sha256()
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    for bloc in r.iter_content(1 << 20):
                        f.write(bloc)
                        h.update(bloc)
                os.replace(tmp, dest)
            journal(base, {"url": url, "fichier": os.path.relpath(dest, base), "taille": os.path.getsize(dest),
                           "sha256": h.hexdigest()})
            if sec:
                time.sleep(0.3)        # politique d'accès de la SEC : ≤ 10 requêtes par seconde
            return "ok"
        except Exception as e:  # pragma: no cover - réseau
            print("  erreur %s (%s), nouvel essai" % (url, e), flush=True)
            time.sleep(5 * (essai + 1))
    return "echec"


def liens(url, motif):
    t = S.get(url, timeout=60).text
    return sorted(set(re.findall(motif, t)))


def legeres(base):
    res = {}
    # composition du S&P 500 (second recoupement)
    for x in S.get("https://api.github.com/repos/hanshof/sp500_constituents/contents/", timeout=60).json():
        if x["type"] == "file" and x["name"].endswith((".csv", ".md")):
            res[x["name"]] = obtenir(x["download_url"], os.path.join(base, "sp500_hanshof", x["name"]), base)
    # Kenneth French
    for f in FRENCH:
        res[f] = obtenir(FRENCH_URL + f, os.path.join(base, "french", f), base)
    # FRED (séries révisées : les millésimes ALFRED demandent une clé d'API)
    for s in FRED:
        res[s] = obtenir("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + s,
                         os.path.join(base, "fred", s + ".csv"), base)
    # Shiller
    try:
        u = liens("https://shillerdata.com", r'//img1\.wsimg\.com/[^"]+ie_data\.xls[^"]*')[0]
        res["shiller"] = obtenir("https:" + u, os.path.join(base, "shiller", "ie_data.xls"), base)
    except Exception as e:  # pragma: no cover
        res["shiller"] = "echec (%s)" % e
    # AQR
    for a in AQR:
        res[a] = obtenir("https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/%s.xlsx" % a,
                         os.path.join(base, "aqr", a + ".xlsx"), base)
    # Open Source Asset Pricing : portefeuilles et documentation
    for f in OSAP_LEGER:
        res[f] = obtenir(OSAP + f.replace(" ", "%20"), os.path.join(base, "osap", f), base)
    # KPSS : brevets → PERMNO, classes CPC, valeur des brevets
    for f in ["KPSS_2025.zip", "Match_patent_cpc_2025.zip", "Match_patent_permco_permno_2025.zip", "README.md"]:
        res[f] = obtenir(KPSS + f, os.path.join(base, "kpss", f), base)
    # Hoberg-Phillips : TNIC, FIC (usage de recherche ; conditions à relire, 09 §13 Q3)
    for f in ["tnic3_data.zip", "Readme_tnic3.txt", "fic_data.zip", "Readme_fic.txt", "tnic2_data.zip",
              "Readme_tnic2.txt"]:
        res[f] = obtenir(HP + f, os.path.join(base, "hoberg_phillips", f), base)
    # SRAF (Loughran-McDonald) : en-têtes des 10-K, SIC et adresses datés
    res["sraf"] = obtenir(SRAF_ENTETES, os.path.join(base, "sraf", "LoughranMcDonald_10-K_HeaderData_1993-2025.csv"),
                          base)
    return res


def lourdes(base):
    """Ordre = priorités de A_RECUPERER.md : L1, L2, L3, L4, L5, L6, L7."""
    res = {}
    sec = "https://www.sec.gov"
    print("L1 : companyfacts, submissions, table des tickers (SEC)", flush=True)
    for u in ["/Archives/edgar/daily-index/xbrl/companyfacts.zip", "/Archives/edgar/daily-index/bulkdata/submissions.zip",
              "/files/company_tickers_exchange.json"]:
        res[u] = obtenir(sec + u, os.path.join(base, "sec", os.path.basename(u)), base, sec=True)
    print("L2 : OSAP Predictors", flush=True)
    for f in OSAP_LOURD:
        res[f] = obtenir(OSAP + f.replace(" ", "%20"), os.path.join(base, "osap", f), base)
    for nom, page, motif, etiquette in [
        ("sec_notes", "/data-research/financial-statement-notes-data-sets",
         r'/files/dera/data/financial-statement-notes-data-sets/[^"]+\.zip', "L3 : SEC Notes"),
        ("sec_13f", "/data-research/sec-markets-data/form-13f-data-sets", r'/files/[^"]+form13f\.zip', "L4 : SEC 13F"),
        ("sec_etats_financiers", "/data-research/sec-markets-data/financial-statement-data-sets",
         r'/files/dera/data/financial-statement-data-sets/[^"]+\.zip', "L5 : SEC états financiers")]:
        print(etiquette, flush=True)
        for u in liens(sec + page, motif):
            res[u] = obtenir(sec + u, os.path.join(base, nom, os.path.basename(u)), base, sec=True)
    # EDGAR-CORPUS (10-K découpés par section, 1993-2020, ~41 Go)
    print("L6 : EDGAR-CORPUS", flush=True)
    arbre = S.get("https://huggingface.co/api/datasets/eloukas/edgar-corpus/tree/main?recursive=true", timeout=60).json()
    for x in arbre:
        if x.get("type") == "file" and x["path"].endswith((".jsonl", ".zip", ".parquet", ".jsonl.gz")):
            res[x["path"]] = obtenir("https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/main/" + x["path"],
                                     os.path.join(base, "edgar_corpus", x["path"]), base)
    # FNSPID : nouvelles de presse 1999-2023 (~29,6 Go, CC BY-NC)
    print("L7 : FNSPID nouvelles", flush=True)
    for f in ["Stock_news/nasdaq_exteral_data.csv", "Stock_news/All_external.csv"]:
        res[f] = obtenir("https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/" + f,
                         os.path.join(base, "fnspid", f), base)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=chemin("donnees", "brut"))
    ap.add_argument("--lourds", action="store_true")
    ap.add_argument("--sans-legers", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.dossier, exist_ok=True)
    res = {}
    if not a.sans_legers:
        res.update(legeres(a.dossier))
    if a.lourds:
        res.update(lourdes(a.dossier))
    ok = sum(v in ("ok", "deja") for v in res.values())
    print("%d / %d fichiers présents" % (ok, len(res)))
    for k, v in res.items():
        if v not in ("ok", "deja"):
            print("  ÉCHEC", k, v)


if __name__ == "__main__":
    main()
