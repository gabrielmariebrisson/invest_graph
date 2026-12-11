"""Univers point-in-time : membres du S&P 500 à chaque fin de mois (DEC-54) et identité des entreprises.

Source : github.com/fja05680/sp500 (liste de Clenow 1996-2019 + changements Wikipedia ensuite). Les symboles y sont
ceux du jour : FB jusqu'en juin 2022, META ensuite.

Identité (09 §5.1) : le CIK de la SEC (l'équivalent gratuit du PERMNO), jamais donné au réseau.
- symbole encore coté : CIK via company_tickers_exchange.json ;
- ancien symbole (renommage) : les documents 10-K / 10-Q portent souvent le symbole en préfixe (« fb-20211231.htm ») ;
  on cherche le CIK dont un dépôt de la même période porte ce préfixe. Si ce CIK est encore coté, ses cours Yahoo
  (sous le symbole actuel) couvrent l'ancienne période.
- sinon (rachat, faillite) : pas de cours gratuits → entreprise écartée et comptée chaque mois (DEC-33).
"""
from __future__ import annotations

import json
import os
import re
import zipfile
from collections import defaultdict

import pandas as pd

from ig import chemin

FICHIER = chemin("donnees", "brut", "sp500", "composants_maj.csv")
ORIGINAL = chemin("donnees", "brut", "sp500", "composants.csv")
SUFFIXE = re.compile(r"^(.+)-(\d{6})$")


def _lire(fichier):
    d = pd.read_csv(fichier, parse_dates=["date"])
    d = d.sort_values("date").drop_duplicates("date", keep="last")     # dates en double : la dernière ligne
    d["symboles"] = d["tickers"].str.split(",").apply(lambda s: set(x.strip() for x in s if x.strip()))
    return d[["date", "symboles"]].reset_index(drop=True)


def composition(fichier=FICHIER, original=ORIGINAL):
    """DataFrame (date, symboles:set) trié, tickers réutilisés désambiguïsés.

    Le fichier d'origine de fja05680 (1996 → janvier 2019, convention Norgate) nomme chaque titre encore coté en
    2019 par son ticker de 2019, sur tout son historique, et chaque titre disparu par son dernier ticker suffixé de
    son mois de sortie : « AGN » = Actavis (ticker AGN à partir de 2015), « AGN-201503 » = l'ancien Allergan.
    Le fichier « Updated » retire les suffixes et FUSIONNE ces paires : il perd 4 à 10 vrais membres avant 2019
    (deux sociétés du même ticker étaient membres en même temps). Jusqu'à la fin du fichier d'origine, on prend
    donc sa composition, complétée par les symboles du fichier « Updated » dont la base y est absente (ex. LIN)."""
    d = _lire(fichier)
    if original is None or not os.path.exists(original):
        return d
    o = _lire(original)
    fin_o = o["date"].max()
    out = []
    for date, s in zip(d["date"], d["symboles"]):
        if date <= fin_o:
            i = o["date"].searchsorted(date, side="right") - 1
            if i >= 0:
                ref = o["symboles"].iloc[i]
                bases = {base_symbole(x) for x in ref}
                s = set(ref) | {x for x in s if x not in bases}
        out.append(s)
    d["symboles"] = out
    return d


def base_symbole(s):
    """« AGN-201503 » → « AGN » ; sinon le symbole lui-même."""
    m = SUFFIXE.match(s)
    return m.group(1) if m else s


def membres_fin_de_mois(debut, fin, fichier=FICHIER):
    """{Period mois: set(symboles)} : dernière composition connue au plus tard le dernier jour du mois."""
    d = composition(fichier)
    out = {}
    for m in pd.period_range(debut, fin, freq="M"):
        fin_m = m.to_timestamp(how="end")
        i = d["date"].searchsorted(fin_m, side="right") - 1
        if i >= 0:
            out[m] = d["symboles"].iloc[i]
    return out


def periodes_symboles(fichier=FICHIER, debut="2011-01-01"):
    """symbole → (première date, dernière date) dans la liste."""
    d = composition(fichier)
    d = d[d["date"] >= pd.Timestamp(debut)]
    p = {}
    for date, s in zip(d["date"], d["symboles"]):
        for x in s:
            a, b = p.get(x, (date, date))
            p[x] = (min(a, date), max(b, date))
    return p


def _tickers_actuels(dossier_sec):
    with open(os.path.join(dossier_sec, "company_tickers_exchange.json")) as f:
        d = json.load(f)
    df = pd.DataFrame(d["data"], columns=d["fields"])
    return df.rename(columns={"name": "nom", "exchange": "bourse"})


def _norm(t):
    return t.upper().replace("-", ".").replace("/", ".")


def prefixes_depots(dossier_sec, ciks):
    """CIK → {préfixe: (premier dépôt, dernier dépôt)} d'après les noms des documents 10-K / 10-Q."""
    import orjson
    out = defaultdict(dict)
    with zipfile.ZipFile(os.path.join(dossier_sec, "submissions.zip")) as z:
        for nom in z.namelist():
            if not nom.startswith("CIK"):
                continue
            try:
                cik = int(nom[3:13])
            except ValueError:
                continue
            if cik not in ciks:
                continue
            d = orjson.loads(z.read(nom))
            bloc = d.get("filings", {}).get("recent", d) if "filings" in d else d
            for f, doc, dt in zip(bloc.get("form", []), bloc.get("primaryDocument", []), bloc.get("filingDate", [])):
                if f not in ("10-K", "10-Q") or "-" not in doc:
                    continue
                p = doc.split("-")[0].upper()
                if not p.isalpha() or len(p) > 5:
                    continue
                a, b = out[cik].get(p, (dt, dt))
                out[cik][p] = (min(a, dt), max(b, dt))
    return out


def resoudre(dossier_sec, debut="2011-01-01", fichier=FICHIER):
    """Table symbole → cik, yahoo (symbole actuel), nom, sic, mode ('actuel' | 'renomme' | 'sans_cours').

    Écrit donnees/derive/univers_symboles.parquet."""
    per = periodes_symboles(fichier, debut)
    tk = _tickers_actuels(dossier_sec)
    tk["sym"] = tk["ticker"].map(_norm)
    actuel = dict(zip(tk["sym"], tk["cik"].astype(int)))
    yahoo_de_cik = {}
    # premier ticker listé d'actions ORDINAIRES (exclut préférentielles « -P… », bons « -W… », unités « -U »)
    ordinaire = tk["ticker"].astype(str).str.contains(r"[-.](?:P[A-Z]?|W[A-Z]?|U|R)$", regex=True) == False  # noqa: E712
    for cik, t in zip(tk.loc[ordinaire, "cik"].astype(int), tk.loc[ordinaire, "ticker"]):
        yahoo_de_cik.setdefault(cik, t)
    lignes = []
    # un symbole suffixé (« AGN-201503 ») désigne toujours une ANCIENNE société : jamais résolu par le ticker actuel
    inconnus = [s for s in per if SUFFIXE.match(s) or _norm(s) not in actuel]
    pref = prefixes_depots(dossier_sec, set(actuel.values())) if inconnus else {}
    index_pref = defaultdict(list)
    for cik, d in pref.items():
        for p, (a, b) in d.items():
            index_pref[p].append((cik, a, b))
    # renommages connus (même société, nouveau ticker) : prioritaires sur la recherche par préfixe
    ren_p = chemin("donnees", "brut", "sp500", "renommages.csv")
    renommages = {}
    if os.path.exists(ren_p):
        r_ = pd.read_csv(ren_p, comment="#")
        renommages = {r.ancien: (r.nouveau if isinstance(r.nouveau, str) and r.nouveau else None, int(r.cik))
                      for r in r_.itertuples()}
    for s, (a, b) in sorted(per.items()):
        suffixe = bool(SUFFIXE.match(s))
        if s in renommages:
            nv, cik_r = renommages[s]
            # CIK vérifié ; ticker de cours du successeur s'il existe (la couverture est contrôlée dans le panneau)
            lignes.append((s, cik_r, nv.replace(".", "-") if nv else None, "renomme" if nv else "sans_cours"))
            continue
        n = _norm(base_symbole(s))
        if not suffixe and n in actuel:
            lignes.append((s, actuel[n], s.replace(".", "-"), "actuel"))
            continue
        cands = {}
        for cik, f0, f1 in index_pref.get(n.replace(".", ""), []):
            # le préfixe doit avoir servi pendant la présence du symbole dans l'indice ; on garde le recouvrement
            lo, hi = max(pd.Timestamp(f0), a), min(pd.Timestamp(f1), b)
            rec = (hi - lo).days
            # symbole suffixé : recouvrement strict (le même préfixe a pu être repris ensuite par la société suivante)
            if rec > (0 if suffixe else -200):
                cands[cik] = max(cands.get(cik, -10**9), rec)
        cands = {c: r for c, r in cands.items() if c in yahoo_de_cik}
        if cands:
            cik = max(cands, key=cands.get)
            lignes.append((s, cik, yahoo_de_cik[cik].replace(".", "-"), "renomme"))
        else:
            lignes.append((s, None, None, "sans_cours"))
    df = pd.DataFrame(lignes, columns=["symbole", "cik", "yahoo", "mode"])
    df["premier"] = df["symbole"].map(lambda s: per[s][0])
    df["dernier"] = df["symbole"].map(lambda s: per[s][1])
    os.makedirs(chemin("donnees", "derive"), exist_ok=True)
    df.to_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    return df
