"""10-K récents des membres depuis EDGAR (DEC-93) : prolonge EDGAR-CORPUS (→ 2020) pour Lazy Prices et toute mesure tirée
du texte des 10-K, jusqu'à aujourd'hui (validation ET test : sans eux, ces colonnes disparaissent après 2020).

Pour chaque CIK du panneau : 10-K déposés depuis 2019-01-01 (liste « recent » de submissions.zip, en main) ; document
principal téléchargé (≤ 8 requêtes / s, politique de la SEC), texte extrait (balises retirées), sections 1 (activité),
1A (risques) et 7 (rapport de gestion) repérées par leurs titres « Item … » — chaque titre apparaît aussi dans la table
des matières : pour chaque item, l'occurrence qui ouvre la section la plus longue est gardée. Seuls les COMPTES DE
MOTS sont conservés (même tokenisation que scripts/lazy_prices.py), le document brut est effacé (disque : 94 % plein).
2019–2020 recouvrent EDGAR-CORPUS : contrôle de la découpe (similarités comparables) et raccord sans rupture.
Sortie : donnees/derive/dix_k_recents.parquet (cik, acc, depot, fin, n_tout, n_1, n_1a, n_7, comptes_gz)
"""
import gzip
import html
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import telecharger_sources as t  # noqa: E402
from ig import chemin  # noqa: E402

MOT = re.compile(r"[a-z]{3,}")
# titre d'item en DÉBUT DE LIGNE seulement (les renvois « see Item 1A » dans le texte ne coupent pas une section)
ITEM = re.compile(r"^[ \t]*item[ \t]*(1a|1b|1c|1|2|3|4|5|6|7a|7|8|9a|9)[ \t]*[\.\:\-–—]?", re.I | re.M)
SORTIE = chemin("donnees", "derive", "dix_k_recents.parquet")



def blocs_depots(z, cik):
    """Tous les blocs de dépôts d'une société dans submissions.zip : la liste « recent » ne garde que les 1 000 derniers
    dépôts (Walmart : depuis 2023-06 seulement) ; les plus anciens sont dans CIK…-submissions-00n.json."""
    try:
        d = json.loads(z.read("CIK%010d.json" % cik))
    except KeyError:
        return []
    out = [d["filings"]["recent"]]
    for x in d["filings"].get("files", []):
        try:
            out.append(json.loads(z.read(x["name"])))
        except KeyError:
            continue
    return out

def texte(h):
    h = re.sub(r"(?is)<(script|style|ix:header).*?</\1>", " ", h)
    h = re.sub(r"(?i)</?(p|div|br|tr|li|h[1-6]|table)\b[^>]*>", "\n", h)      # blocs → retours à la ligne
    h = re.sub(r"(?s)<[^>]+>", " ", h)
    h = html.unescape(h).replace("\xa0", " ")
    h = re.sub(r"[ \t]+", " ", h)
    return re.sub(r"\n\s*\n+", "\n", h)


def sections(tx):
    pos = [(m.start(), m.group(1).lower()) for m in ITEM.finditer(tx)]
    out = {}
    for it in ("1", "1a", "7"):
        meilleur = ""
        for k, (p, i) in enumerate(pos):
            if i != it:
                continue
            fin = next((q for q, j in pos[k + 1:] if j != it), len(tx))
            if fin - p > len(meilleur):
                meilleur = tx[p:fin]
        out[it] = meilleur
    return out


def un_10k(cik, acc, doc):
    url = "https://www.sec.gov/Archives/edgar/data/%d/%s/%s" % (cik, acc.replace("-", ""), doc)
    r = t.S.get(url, timeout=120)
    time.sleep(0.125)
    if r.status_code != 200:
        return None
    tx = texte(r.text)
    s = sections(tx)
    c = {"tout": Counter(MOT.findall(tx.lower()))}
    c.update({k: Counter(MOT.findall(v.lower())) for k, v in s.items()})
    return c


def main(depuis="2019-01-01"):
    from extraire_notes_liens import ciks_membres
    ciks = sorted(ciks_membres())
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    deja = set()
    lignes = []
    if os.path.exists(SORTIE):
        ancien = pd.read_parquet(SORTIE)
        deja = set(ancien["acc"])
        lignes = ancien.to_dict("records")
    taches = []
    for cik in ciks:
        for r in blocs_depots(z, cik):
            for i, f in enumerate(r["form"]):
                if f in ("10-K", "10-KT") and r["filingDate"][i] >= depuis and r["accessionNumber"][i] not in deja:
                    deja.add(r["accessionNumber"][i])
                    taches.append((cik, r["accessionNumber"][i], r["primaryDocument"][i], r["filingDate"][i],
                                   r["reportDate"][i]))
    print("%d 10-K à télécharger (%d déjà faits)" % (len(taches), len(deja)), flush=True)
    for k, (cik, acc, doc, depot, fin) in enumerate(taches):
        try:
            c = un_10k(cik, acc, doc)
        except Exception as e:  # réseau : on continue, le dépôt sera repris au prochain lancement
            print("  %s : %s" % (acc, e), flush=True)
            continue
        if c is None:
            continue
        lignes.append({"cik": cik, "acc": acc, "depot": depot, "fin": fin,
                       **{"n_" + s: sum(v.values()) for s, v in c.items()},
                       "comptes_gz": gzip.compress(json.dumps(c).encode())})
        if (k + 1) % 200 == 0:
            pd.DataFrame(lignes).to_parquet(SORTIE, index=False)
            print("  %d / %d" % (k + 1, len(taches)), flush=True)
    d = pd.DataFrame(lignes)
    d.to_parquet(SORTIE, index=False)
    print("total : %d 10-K, %d sociétés ; sections trouvées : 1 %.0f %%, 1A %.0f %%, 7 %.0f %%" % (
        len(d), d["cik"].nunique(), 100 * (d["n_1"] > 500).mean(), 100 * (d["n_1a"] > 500).mean(),
        100 * (d["n_7"] > 500).mean()), flush=True)


if __name__ == "__main__":
    main()
