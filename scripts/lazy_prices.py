"""« Lazy Prices » (Cohen, Malloy & Nguyen 2020), T-11 SANS LLM : similarité d'un 10-K avec celui de l'année précédente.

Source : EDGAR-CORPUS (donnees/brut/edgar_corpus, 10-K découpés par section, 1993 → 2020), en main. Pour chaque CIK
du panneau et chaque année : fréquences des mots (minuscules, mots alphabétiques de 3 lettres ou plus) des sections
1 (activité), 1A (facteurs de risque), 7 (rapport de gestion) et du document entier ; similarité cosinus avec le
10-K de l'année précédente. Une similarité faible (« changeur ») annonce des rendements plus faibles (article : jusqu'à
58 pb par mois pondéré par la capitalisation, accumulés sur 6 mois).
Datation : date de dépôt du 10-K (submissions SEC, en main) ; à défaut clôture de l'exercice + 100 jours.
Sortie : donnees/derive/lazy_prices.parquet (cik, annee, depot, sim_tout, sim_1, sim_1a, sim_7, var_longueur)
"""
import glob
import json
import os
import re
import sys
import zipfile
from collections import Counter

import numpy as np
import orjson
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from extraire_notes_liens import ciks_membres  # noqa: E402

MOT = re.compile(r"[a-z]{3,}")
SECTIONS = {"sim_1": "section_1", "sim_1a": "section_1A", "sim_7": "section_7"}
# DEC-95 : dictionnaires (mots simples : seuls les comptes de mots sont conservés)
DICO = {
    "avantage_marque": ["brand", "brands", "trademark", "trademarks", "reputation", "loyalty"],
    "avantage_brevets": ["patent", "patents", "patented", "proprietary", "intellectual"],
    "avantage_reseau": ["network", "networks", "platform", "platforms", "ecosystem", "marketplace", "subscribers"],
    "avantage_cout": ["scale", "efficiencies", "lowest", "vertically", "economies"],
    "avantage_reglementaire": ["regulated", "franchise", "franchises", "exclusive", "concession"],
    "client_etat": ["defense", "military", "army", "navy", "pentagon"],   # « federal » = réglementation
}


def compte(t):
    return Counter(MOT.findall((t or "").lower()))


def cosinus(a, b):
    if not a or not b:
        return np.nan
    commun = set(a) & set(b)
    num = sum(a[w] * b[w] for w in commun)
    na = np.sqrt(sum(v * v for v in a.values()))
    nb = np.sqrt(sum(v * v for v in b.values()))
    return num / (na * nb) if na and nb else np.nan


def dates_10k(ciks):
    """(cik, année de l'exercice) → date de dépôt du 10-K, d'après submissions.zip (récent + pages anciennes)."""
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    noms = set(z.namelist())
    out = {}
    for c in ciks:
        fichiers = ["CIK%010d.json" % c] + sorted(n for n in noms if n.startswith("CIK%010d-submissions" % c))
        for f in fichiers:
            if f not in noms:
                continue
            j = orjson.loads(z.read(f))
            r = j.get("filings", {}).get("recent", j)
            for forme, depot, periode in zip(r.get("form", []), r.get("filingDate", []), r.get("reportDate", [])):
                if forme in ("10-K", "10-K405", "10-KSB") and periode:
                    out.setdefault((c, int(periode[:4])), depot)
    return out


def main():
    ciks = ciks_membres()
    textes = {}                                      # (cik, annee) → {section: Counter}
    for f in sorted(glob.glob(chemin("donnees", "brut", "edgar_corpus", "*", "*.jsonl"))):
        n = 0
        with open(f, "rb") as fh:
            for ligne in fh:
                m = re.match(rb'\{"filename":"(\d+)_(\d{4})', ligne[:60])
                if not m or int(m.group(1)) not in ciks:
                    continue
                d = orjson.loads(ligne)
                c, an = int(d["cik"]), int(d["year"])
                sec = {k: compte(d.get(v)) for k, v in SECTIONS.items()}
                tout = Counter()
                for v in sec.values():
                    tout.update(v)
                sec["sim_tout"] = tout
                sec["_n"] = sum(tout.values())
                textes[(c, an)] = sec
                n += 1
        print("  %s : %d 10-K du panneau" % (os.path.relpath(f, chemin("donnees", "brut", "edgar_corpus")), n),
              flush=True)
    dates = dates_10k({c for c, _ in textes})
    # DEC-93 : 10-K récents (EDGAR, scripts/telecharger_10k_recents.py) pour les années après la fin d'EDGAR-CORPUS ;
    # même définition (sim_tout = sections 1 + 1A + 7) ; recouvrement 2019–2020 comparé, jamais mélangé dans une paire
    pr = chemin("donnees", "derive", "dix_k_recents.parquet")
    if os.path.exists(pr):
        import gzip
        r = pd.read_parquet(pr)
        rec = {}
        for x in r.itertuples():
            c_ = json.loads(gzip.decompress(x.comptes_gz))
            sec = {"sim_1": Counter(c_.get("1", {})), "sim_1a": Counter(c_.get("1a", {})), "sim_7": Counter(c_.get("7", {}))}
            tout = Counter()
            for v in sec.values():
                tout.update(v)
            sec["sim_tout"] = tout
            sec["_n"] = sum(tout.values())
            an = int(str(x.fin)[:4]) if x.fin else int(str(x.depot)[:4]) - 1
            rec[(int(x.cik), an)] = sec
            dates.setdefault((int(x.cik), an), x.depot)
        dernier = max(an for _, an in textes) if textes else 0
        comp = []
        for (c, an), s in rec.items():
            if (c, an - 1) in rec and (c, an) in textes and (c, an - 1) in textes:
                comp.append((cosinus(s["sim_tout"], rec[(c, an - 1)]["sim_tout"]),
                             cosinus(textes[(c, an)]["sim_tout"], textes[(c, an - 1)]["sim_tout"])))
        if comp:
            cc = np.array(comp, float)
            ok = np.isfinite(cc).all(1)
            print("  recouvrement EDGAR-CORPUS / 10-K récents : %d paires, corrélation des similarités %.2f, "
                  "moyennes %.3f / %.3f" % (ok.sum(), np.corrcoef(cc[ok, 0], cc[ok, 1])[0, 1], cc[ok, 1].mean(),
                                             cc[ok, 0].mean()), flush=True)
        n_aj = 0
        for (c, an), s in rec.items():
            if an > dernier or (c, an) not in textes:
                if (c, an - 1) in rec:                         # paire entièrement tirée des 10-K récents
                    textes[(c, an)] = s
                    textes[(c, an - 1, "rec")] = rec[(c, an - 1)]
                    n_aj += 1
        print("  10-K récents ajoutés : %d années-sociétés après %d" % (n_aj, dernier), flush=True)
    lignes = []
    for (c, an, *_src), s in textes.items():
        if _src:
            continue
        p = textes.get((c, an - 1, "rec")) if (c, an - 1, "rec") in textes else textes.get((c, an - 1))
        if p is None:
            continue
        depot = dates.get((c, an))
        depot = pd.Timestamp(depot) if depot else pd.Timestamp(an, 12, 31) + pd.Timedelta(days=100)
        lig = {"cik": c, "annee": an, "depot": depot}
        for k in ["sim_tout", "sim_1", "sim_1a", "sim_7"]:
            lig[k] = cosinus(s[k], p[k])
        lig["var_longueur"] = np.log((s["_n"] + 1) / (p["_n"] + 1))
        lignes.append(lig)
    out = pd.DataFrame(lignes)
    out.to_parquet(chemin("donnees", "derive", "lazy_prices.parquet"), index=False)
    # DEC-95 : sources de l'avantage (09 §7, 5 sources de Morningstar) et client État, par dictionnaire de mots sur la
    # section 1 (activité), en fréquence pour 1 000 mots ; mêmes 10-K, même datation que Lazy Prices
    tx = []
    for (c, an, *_src), s in textes.items():
        if _src:
            continue
        sec1 = s["sim_1"] if sum(s["sim_1"].values()) >= 500 else s["sim_tout"]
        n = sum(sec1.values())
        if n < 500:
            continue
        depot = dates.get((c, an))
        depot = pd.Timestamp(depot) if depot else pd.Timestamp(an, 12, 31) + pd.Timedelta(days=100)
        lig = {"cik": c, "annee": an, "depot": depot}
        for nom, mots in DICO.items():
            lig[nom] = 1000.0 * sum(sec1.get(m, 0) for m in mots) / n
        tx.append(lig)
    tx = pd.DataFrame(tx)
    tx.to_parquet(chemin("donnees", "derive", "texte_10k.parquet"), index=False)
    print("texte des 10-K : %d sociétés-années ; moyennes pour 1 000 mots : %s" % (
        len(tx), tx[list(DICO)].mean().round(2).to_dict()))
    print("total : %d paires d'années, %d sociétés ; dates de dépôt trouvées : %.0f %%" % (
        len(out), out["cik"].nunique(), 100 * np.mean([(c, a) in dates for c, a in zip(out["cik"], out["annee"])])))
    print(out[["sim_tout", "sim_1", "sim_1a", "sim_7"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
