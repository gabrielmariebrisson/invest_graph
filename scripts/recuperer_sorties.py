"""Sorties des anciens membres du S&P 500 : CIK, formulaire 25, derniers 8-K (rachat, radiation, contrôle).

1. Nom de la société retirée (Wikipedia « Historical components », colonne retrait_nom) → CIK, par comparaison
   avec le nom actuel et les anciens noms de chaque entité de submissions.zip (SEC). Un CIK n'est retenu que s'il a
   déposé un 10-K ou 10-Q pendant la présence du symbole dans l'indice ; si plusieurs restent, le plus actif.
2. Pour ce CIK : formulaire 25 / 25-NSE (radiation) et 8-K dont les items contiennent 2.01 (réalisation d'une
   acquisition), 3.01 (radiation) ou 5.01 (changement de contrôle), de 12 mois avant à 4 mois après la sortie.
3. Téléchargement du document principal de ces 8-K et de leurs pièces EX-99 (communiqués), pour extraire ensuite
   les conditions (numéraire, parité, CVR) avec citation.
Sorties : donnees/brut/sec_sorties/<symbole>/… et donnees/derive/sorties_index.csv
"""
import json
import os
import re
import sys
import time
import zipfile

import orjson
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees.univers import base_symbole  # noqa: E402

CFG = charger_config()
S = requests.Session()
S.headers["User-Agent"] = CFG["donnees"]["user_agent_sec"]
DEST = chemin("donnees", "brut", "sec_sorties")
MOTS = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|the|n\.?v|s\.?a|l\.?p|lp|llc|trust|international|intl|new|del|de)\b"


def norm(n):
    n = str(n).lower()
    n = re.sub(r"/[a-z0-9 .]*/?", " ", n)          # suffixes de la SEC : « AETNA INC /PA/ », « /DE/ », « /NEW/ »
    n = n.replace("&", " and ")
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    n = re.sub(MOTS, " ", n)
    return re.sub(r"\s+", " ", n).strip()


def jetons(n):
    """Ensemble de mots significatifs : initiales regroupées (« c r » → « cr »), pluriels retirés."""
    mots = norm(n).split()
    out, lettres = [], ""
    for m in mots:
        if len(m) == 1:
            lettres += m
            continue
        if lettres:
            out.append(lettres)
            lettres = ""
        out.append(m[:-1] if len(m) > 3 and m.endswith("s") else m)
    if lettres:
        out.append(lettres)
    return frozenset(out)


def index_jetons(cibles_j):
    """Second passage : entités dont les mots CONTIENNENT tous ceux d'une cible (ordre libre)."""
    z = zipfile.ZipFile(chemin(CFG["donnees"]["sec"], "submissions.zip"))
    trouve = {}
    for n in z.namelist():
        if not n.startswith("CIK") or "-submissions-" in n:
            continue
        d = orjson.loads(z.read(n))
        noms = [d.get("name", "")] + [f.get("name", "") for f in d.get("formerNames", [])]
        js = [jetons(x) for x in noms if x]
        for c in cibles_j:
            if any(c <= j for j in js):
                r = d.get("filings", {}).get("recent", {})
                dep = list(zip(r.get("form", []), r.get("filingDate", []),
                               r.get("items", [""] * len(r.get("form", []))), r.get("accessionNumber", []),
                               r.get("primaryDocument", [])))
                trouve.setdefault(c, []).append({"cik": int(d["cik"]), "nom": d.get("name"), "depots": dep})
    return trouve


def index_prefixes(bases):
    """Troisième passage : entités (TOUTES, cotées ou non) dont un 10-K / 10-Q porte en préfixe l'un des tickers
    cherchés (« fb-20151231.htm »). Renvoie {base: [candidats]}."""
    z = zipfile.ZipFile(chemin(CFG["donnees"]["sec"], "submissions.zip"))
    trouve = {}
    for n in z.namelist():
        if not n.startswith("CIK") or "-submissions-" in n:
            continue
        d = orjson.loads(z.read(n))
        r = d.get("filings", {}).get("recent", {})
        prefs = {doc.split("-")[0].lower() for f, doc in zip(r.get("form", []), r.get("primaryDocument", []))
                 if f in ("10-K", "10-Q") and "-" in doc}
        inter = prefs & bases
        if inter:
            dep = list(zip(r.get("form", []), r.get("filingDate", []),
                           r.get("items", [""] * len(r.get("form", []))), r.get("accessionNumber", []),
                           r.get("primaryDocument", [])))
            for b in inter:
                trouve.setdefault(b, []).append({"cik": int(d["cik"]), "nom": d.get("name"), "depots": dep})
    return trouve


def cibles():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    w = pd.read_csv(chemin("donnees", "brut", "wikipedia", "sp500_changements_historiques.csv"), parse_dates=["date"])
    m = u[u["mode"] == "sans_cours"].copy()
    m["base"] = m["symbole"].map(base_symbole)
    nm_p = chemin("donnees", "brut", "sp500", "noms_radies.csv")
    noms_manuels = dict(pd.read_csv(nm_p, comment="#")[["symbole", "nom"]].values) if os.path.exists(nm_p) else {}
    cm_p = chemin("donnees", "brut", "sp500", "cik_manuels.csv")
    cik_manuels = {k: int(v) for k, v in pd.read_csv(cm_p, comment="#")[["symbole", "cik"]].values} \
        if os.path.exists(cm_p) else {}
    out = []
    for r in m.itertuples():
        x = w[(w["retrait_ticker"] == r.base) & (w["date"] >= r.dernier - pd.Timedelta(days=60)) &
              (w["date"] <= r.dernier + pd.Timedelta(days=60))]
        if not len(x):
            x = w[w["retrait_ticker"] == r.base]
        nom = x["retrait_nom"].iloc[0] if len(x) else None
        if r.symbole in noms_manuels:            # nom de l'ancienne société (donnees/brut/sp500/noms_radies.csv)
            nom = noms_manuels[r.symbole]
        cik_r = cik_manuels.get(r.symbole, None if pd.isna(r.cik) else int(r.cik))
        out.append({"symbole": r.symbole, "base": r.base, "premier": r.premier, "dernier": r.dernier,
                    "cik_connu": cik_r, "nom": nom,
                    "motif": x["categorie"].iloc[0] if len(x) else None,
                    "date_wiki": x["date"].iloc[0] if len(x) else None})
    return pd.DataFrame(out)


def index_noms(noms_cibles):
    """Parcourt submissions.zip une fois : CIK dont le nom (actuel ou ancien) correspond à une cible."""
    z = zipfile.ZipFile(chemin(CFG["donnees"]["sec"], "submissions.zip"))
    trouve = {}
    for i, n in enumerate(z.namelist()):
        if not n.startswith("CIK") or "-submissions-" in n:
            continue
        d = orjson.loads(z.read(n))
        noms = [d.get("name", "")] + [f.get("name", "") for f in d.get("formerNames", [])]
        cles = {norm(x) for x in noms if x}
        inter = cles & noms_cibles
        if inter:
            r = d.get("filings", {}).get("recent", {})
            dep = list(zip(r.get("form", []), r.get("filingDate", []), r.get("items", [""] * len(r.get("form", []))),
                           r.get("accessionNumber", []), r.get("primaryDocument", [])))
            for c in inter:
                trouve.setdefault(c, []).append({"cik": int(d["cik"]), "nom": d.get("name"), "depots": dep})
        if i % 100000 == 0:
            print("  submissions : %d entités lues" % i, flush=True)
    return trouve


def main():
    os.makedirs(DEST, exist_ok=True)
    c = cibles()
    print("%d sociétés radiées ; %d avec un nom Wikipedia ; %d avec un CIK déjà connu" % (
        len(c), c["nom"].notna().sum(), c["cik_connu"].notna().sum()), flush=True)
    idx = index_noms({norm(n) for n in c["nom"].dropna()})
    # second passage pour les noms sans correspondance exacte
    # passage tolérant pour TOUS les noms : un nom exact peut désigner une filiale homonyme inactive
    # (« AK STEEL CORP » au lieu de « AK STEEL HOLDING CORP ») ; les candidats des deux passages sont réunis
    tous = [n for n in c["nom"].dropna().unique()]
    idx_j = index_jetons({jetons(n) for n in tous if jetons(n)})
    for n in tous:
        if jetons(n) in idx_j:
            deja = {x["cik"] for x in idx.get(norm(n), [])}
            idx[norm(n)] = idx.get(norm(n), []) + [x for x in idx_j[jetons(n)] if x["cik"] not in deja]
    sans_nom = {b.lower().replace(".", "") for b in c["base"]}
    idx_pref = index_prefixes(sans_nom)
    print("préfixes 10-K retrouvés pour %d tickers" % len(idx_pref), flush=True)
    lignes = []
    for r in c.itertuples():
        cands = []
        connu = pd.notna(r.cik_connu)           # attention : NaN est « vrai » en Python
        if connu:
            cands = [x for v in idx.values() for x in v if x["cik"] == int(r.cik_connu)] or \
                [{"cik": int(r.cik_connu), "nom": None, "depots": None}]
        elif isinstance(r.nom, str) and r.nom:
            cands = idx.get(norm(r.nom), [])

        def actif(x):  # nombre de 10-K / 10-Q déposés pendant la présence dans l'indice
            if not x["depots"]:
                return 0
            return sum(f in ("10-K", "10-Q") and str(r.premier.date()) <= d <= str(r.dernier.date())
                       for f, d, *_ in x["depots"])
        def fin_proche(x):  # écart (jours) entre le dernier 10-K/10-Q et la sortie de l'indice : une société
            # radiée cesse de déposer ; celle qui a repris son nom continue (ex. Chubb Ltd, ex-ACE)
            if not x["depots"]:
                return 10 ** 6
            d = [pd.Timestamp(dd) for f, dd, *_ in x["depots"] if f in ("10-K", "10-Q")]
            return abs((max(d) - r.dernier).days) if d else 10 ** 6
        if not cands:
            # repli : préfixe des documents 10-K / 10-Q (ticker de l'époque), toutes entités confondues
            cands = idx_pref.get(r.base.lower().replace(".", ""), [])
        cands = sorted(cands, key=lambda x: (actif(x) == 0, fin_proche(x), -actif(x)))
        choix = cands[0] if cands and (actif(cands[0]) > 0 or connu) else None
        ligne = {"symbole": r.symbole, "nom_wiki": r.nom, "motif": r.motif, "dernier": r.dernier.date(),
                 "cik": choix["cik"] if choix else None, "nom_sec": choix["nom"] if choix else None,
                 "n_candidats": len(cands), "form25": None, "huit_k": []}
        if choix and choix["depots"]:
            lo, hi = str((r.dernier - pd.Timedelta(days=365)).date()), str((r.dernier + pd.Timedelta(days=120)).date())
            for f, d, it, acc, doc in choix["depots"]:
                if not (lo <= d <= hi):
                    continue
                if f in ("25", "25-NSE") and not ligne["form25"]:
                    ligne["form25"] = d
                if f == "8-K" and re.search(r"\b(2\.01|3\.01|5\.01)\b", str(it)):
                    ligne["huit_k"].append({"date": d, "items": it, "acc": acc, "doc": doc})
        lignes.append(ligne)
    # téléchargement des 8-K retenus et de leurs pièces EX-99
    for l in lignes:
        for k in l["huit_k"]:
            dossier = os.path.join(DEST, l["symbole"])
            os.makedirs(dossier, exist_ok=True)
            acc = k["acc"].replace("-", "")
            base = "https://www.sec.gov/Archives/edgar/data/%d/%s/" % (l["cik"], acc)
            try:
                ix = S.get(base + "index.json", timeout=60).json()
                time.sleep(0.15)
            except Exception:
                continue
            for it in ix.get("directory", {}).get("item", []):
                nomf = it["name"]
                if nomf == k["doc"] or re.search(r"ex-?99", nomf, re.I):
                    f = os.path.join(dossier, "%s_%s" % (k["date"], nomf))
                    if os.path.exists(f) or not nomf.endswith((".htm", ".html", ".txt")):
                        continue
                    rr = S.get(base + nomf, timeout=60)
                    time.sleep(0.15)
                    if rr.status_code == 200:
                        open(f, "wb").write(rr.content)
    df = pd.DataFrame([{**{k: v for k, v in l.items() if k != "huit_k"}, "n_8k": len(l["huit_k"]),
                        "dates_8k": ";".join(x["date"] for x in l["huit_k"])} for l in lignes])
    df.to_csv(chemin("donnees", "derive", "sorties_index.csv"), index=False)
    json.dump(lignes, open(os.path.join(DEST, "index.json"), "w"), indent=1, default=str)
    print("CIK trouvé : %d / %d ; formulaire 25 : %d ; avec 8-K de sortie : %d" % (
        df["cik"].notna().sum(), len(df), df["form25"].notna().sum(), (df["n_8k"] > 0).sum()), flush=True)


if __name__ == "__main__":
    main()
