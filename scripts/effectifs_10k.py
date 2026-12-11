"""Effectifs déclarés dans la section 1 des 10-K (plan/09 §6, canal main-d'œuvre : sensibilité = effectifs / CA ;
BASES_MANQUANTES §2.10 : dei:EntityNumberOfEmployees ne couvre que 56 entreprises).

Sans LLM : « approximately 12,500 employees », « we had 12,500 full-time employees », « workforce of 12,500 » ; on
garde le PREMIER nombre précédé (≤ 40 caractères) d'un mot d'effectif (approximately, about, had, employ, total,
workforce), entre 10 et 3 000 000 ; la phrase est conservée pour contrôle.
Sources : EDGAR-CORPUS (section_1, 1993 → 2020) ; 10-K récents (2019+) retéléchargés depuis EDGAR (texte entier : la
rubrique « Human Capital », obligatoire depuis fin 2020, est dans l'item 1). Datation : dépôt du 10-K, comme Lazy Prices.
Sortie : donnees/derive/effectifs_10k.parquet (cik, annee, depot, effectifs, phrase, source).
Usage : python scripts/effectifs_10k.py [corpus|recents|tout|complement]
"""
import glob
import os
import re
import sys
import time
import zipfile

import orjson
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

NB = r"(\d+(?:\.\d+)?\s*(?:million|thousand)|\d{1,3}(?:,\d{3})+|\d{2,7})"
# « 82,500 and 79,000 employees » ; « and » seulement : une virgule faisait lire « of 2025, 419 employees » → 2 025
NB2 = r"(?:\s+and\s+(?:approximately\s+)?\d[\d,.]*(?:\s*(?:million|thousand))?)?"
QUAL = r"(?:(?:full[- ]time|part[- ]time|regular|permanent|active|total|global|worldwide)\s+(?:and\s+part[- ]time\s+)?)*"
QUAL += r"(?:equivalent\s+)?"
# A : noms d'effectif sûrs ; B : « people / persons », seulement après un mot de la famille « employ »
R = re.compile(r"(approximately|about|had|employ\w*|total of|workforce of|a total|consisted of|comprised? of|"
               r"over|more than|nearly|headcount of|totaled|totaling|of)[^.\d]{0,40}?(?<![\d,.$])" + NB + NB2 +
               r"\s+" + QUAL + r"(employees|associates|team members|colleagues|FTEs|full[- ]time equivalents|people|"
               r"persons)", re.I)
W = re.compile(r"(?:workforce|employees|headcount)\s+(?:of|was|totaled|totaling|numbered)\s+(?:approximately\s+|about\s+)?"
               + NB, re.I)
# Sous-total collé au nombre (audit d'échantillon du 29/11/2026 : Safeway « contracts covering 19,000 employees »,
# Regeneron « 550 people at our Rensselaer facility », NOV « 24 employees represented by unions », PSEG 7 900 syndiqués,
# JPMorgan « 16,000 employees in the U.K. ») : quand le total n'est pas écrit, le plus grand candidat était un sous-total.
# Contexte cherché dans les 50 caractères avant et 40 après le nombre seulement (une phrase voisine sur les syndiqués ne
# disqualifie pas le total : Boeing, Berkshire).
from ig.donnees.effectifs_regles import sous_total  # noqa: E402  (règles communes, voir le module)
SORTIE = chemin("donnees", "derive", "effectifs_10k.parquet")


# décompte officiel daté (« As of December 31, 2018, the Company had a total of 35,063 employees ») : cherché dans
# TOUT le 10-K, prioritaire ; l'item 1 seul manquait le total quand le découpage des sections était imparfait (NOV 2018,
# Regeneron 2012 : un sous-total de l'item 1 l'emportait)
DATE_TOTAL = re.compile(r"(?:as of|at|on)\s+(?:the end of\s+)?(?:(?:january|february|march|april|may|june|july|august|"
                        r"september|october|november|december)\s+\d{1,2},?\s+)?(?:fiscal\s+)?(?:19|20)\d\d"
                        r"(?:\s+and\s+(?:19|20)\d\d)?,?[^.]{0,80}?"
                        r"(?:had|employed|employ|was|were|totaled|of)\s+(?:a total of\s+|approximately\s+|about\s+|"
                        r"over\s+|more than\s+|nearly\s+)*" + NB + NB2 + r"\s+" + QUAL +
                        r"(?:employees|associates|team members|colleagues|people|persons|full[- ]time equivalents)", re.I)


def total_date(texte):
    """Plus grand décompte daté du document (hors sous-totaux)."""
    best = None
    for m in DATE_TOTAL.finditer(texte or ""):
        v = _nombre(m.group(1))
        if not 10 <= v <= 3_000_000 or re.fullmatch(r"(19|20)\d\d", m.group(1).strip()):
            continue
        if sous_total(texte, m.start(1), m.end()):
            continue
        if best is None or v > best[0]:
            best = (v, re.sub(r"\s+", " ", texte[max(0, m.start() - 20):m.end() + 20]))
    return best


def _nombre(x):
    x = x.replace(",", "").strip()
    for mot, f in (("million", 1e6), ("thousand", 1e3)):
        if mot in x.lower():
            return int(round(float(re.sub(r"[^\d.]", "", x)) * f))
    return int(x)


def extraire(texte):
    """Effectif total : PLUS GRAND des nombres d'effectif de la section (le premier est souvent un sous-total :
    syndiqués, un segment, l'étranger) ; « people / persons » seulement après « employ ». Validation sur 20 grandes
    entreprises (exercice 2022) : 18 / 20 à 10 % près ; IBM, Chevron sans valeur (effectif en tableau ou en
    annexe, hors texte de l'item 1)."""
    if not texte:
        return None, None
    best = None
    for rx, g in ((R, 2), (W, 1)):
        for m in rx.finditer(texte):
            v = _nombre(m.group(g))
            if not 10 <= v <= 3_000_000:
                continue
            if re.fullmatch(r"(19|20)\d\d", m.group(g).strip()):   # année (« December 31, 2025 »), pas un effectif
                continue
            if sous_total(texte, m.start(g), m.end()):
                continue
            if rx is R and m.group(3).lower() in ("people", "persons") and not m.group(1).lower().startswith("employ"):
                continue
            if best is None or v > best[0]:
                best = (v, re.sub(r"\s+", " ", texte[max(0, m.start() - 60):m.end() + 20]))
    return best if best else (None, None)


def corpus(ciks):
    from effectifs_regles_v4 import extraire2
    lignes = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "edgar_corpus", "*", "*.jsonl"))):
        with open(f, "rb") as fh:
            for ligne in fh:
                m = re.match(rb'\{"filename":"(\d+)_(\d{4})', ligne[:60])
                if not m or int(m.group(1)) not in ciks:
                    continue
                d = orjson.loads(ligne)
                td = total_date(d.get("section_1"))
                # règles v4 (E22, 08/12/2026) : scripts/effectifs_regles_v4.py
                v, ph = td if td else extraire2(d.get("section_1"), cik=int(d["cik"]))
                if v:
                    lignes.append({"cik": int(d["cik"]), "annee": int(d["year"]), "effectifs": v, "phrase": ph,
                                   "source": "edgar_corpus"})
        print("  %s : %d" % (os.path.relpath(f, chemin("donnees", "brut", "edgar_corpus")), len(lignes)), flush=True)
    return pd.DataFrame(lignes)


# suppressions de postes (« expected future workforce reductions of approximately 1,000 employees », Pitney Bowes 2003)
REDUCTION = re.compile(r"reduc|eliminat|terminat|severance|layoff|restructur|headcount (?:de|in)crease", re.I)


def corpus_tout(ciks, deja):
    """D5 hors ligne (29/11) : pour les sociétés-années d'EDGAR-CORPUS SANS effectif, décompte officiel daté
    (`total_date`, « As of December 31, 2010, we had approximately 10,400 employees ») cherché dans TOUTES les sections
    (l'item 1 seul le manque quand il renvoie au rapport annuel ou quand le découpage est imparfait). Seule la forme
    datée est acceptée hors de l'item 1 : « employees » ailleurs (retraites, rémunération) donnerait de faux nombres."""
    lignes = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "edgar_corpus", "*", "*.jsonl"))):
        with open(f, "rb") as fh:
            for ligne in fh:
                m = re.match(rb'\{"filename":"(\d+)_(\d{4})', ligne[:60])
                if not m or int(m.group(1)) not in ciks or (int(m.group(1)), int(m.group(2))) in deja:
                    continue
                d = orjson.loads(ligne)
                tout = "\n".join(v for k, v in d.items() if k.startswith("section_") and isinstance(v, str))
                td = total_date(tout)
                if td and not REDUCTION.search(td[1]):
                    lignes.append({"cik": int(d["cik"]), "annee": int(d["year"]), "effectifs": td[0], "phrase": td[1],
                                   "source": "edgar_corpus_tout"})
        print("  %s : %d" % (os.path.relpath(f, chemin("donnees", "brut", "edgar_corpus")), len(lignes)), flush=True)
    return pd.DataFrame(lignes)


def recents(ciks, depuis="2019-01-01", accs=None, sortie=None, pause=0.125, v4=False):
    """10-K EDGAR depuis `depuis` ; `accs` : seulement ces dépôts (complément) ; `sortie` : fichier de reprise ;
    `pause` entre requêtes (1 s quand un autre téléchargement SEC tourne : limite de 10 requêtes/s au total) ;
    `v4` : règles scripts/effectifs_regles_v4.py (E22, 08/12/2026)."""
    import telecharger_10k_recents as t10
    from effectifs_regles_v4 import extraire2
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    taches = []
    vus = set()
    for cik in sorted(ciks):
        for r in t10.blocs_depots(z, cik):      # « recent » + fichiers annexes (au-delà de 1 000 dépôts)
            for i, f in enumerate(r["form"]):
                if f in ("10-K", "10-KT") and r["filingDate"][i] >= depuis and r["accessionNumber"][i] not in vus \
                        and (accs is None or r["accessionNumber"][i] in accs):
                    vus.add(r["accessionNumber"][i])
                    taches.append((cik, r["accessionNumber"][i], r["primaryDocument"][i], r["filingDate"][i],
                                   r["reportDate"][i]))
    # reprise : les 10-K déjà lus (trouvés ou non) ne sont pas redemandés ; ceux perdus par une coupure réseau le sont
    pr = sortie or SORTIE.replace(".parquet", "_recents.parquet")
    lus = set()
    lignes = []
    if os.path.exists(pr):
        anc = pd.read_parquet(pr)
        if "acc" in anc:
            lignes = anc.to_dict("records")
        pl = pr.replace(".parquet", "_lus.txt")
        if os.path.exists(pl):
            lus = set(open(pl).read().split())
    taches = [x for x in taches if x[1] not in lus]
    journal = open(pr.replace(".parquet", "_lus.txt"), "a")
    print("10-K récents : %d à lire" % len(taches), flush=True)
    for k, (cik, acc, doc, depot, fin) in enumerate(taches):
        url = "https://www.sec.gov/Archives/edgar/data/%d/%s/%s" % (cik, acc.replace("-", ""), doc)
        try:
            r = t10.t.S.get(url, timeout=120)
        except Exception as e:  # réseau : on continue
            print("  %s : %s" % (acc, e), flush=True)
            time.sleep(5)
            continue
        time.sleep(pause)
        journal.write(acc + "\n")
        journal.flush()
        if r.status_code != 200:
            continue
        tx = t10.texte(r.text)
        s1 = t10.sections(tx).get("1") or tx
        td = total_date(tx)
        if td:
            v, ph = td
        else:
            ex_ = (lambda x: extraire2(x, cik=cik)) if v4 else extraire
            v, ph = ex_(s1)
            if not v and s1 is not tx:
                v, ph = ex_(tx)
        if v:
            lignes.append({"cik": cik, "acc": acc, "annee": int(fin[:4]) if fin else int(depot[:4]) - 1, "depot": depot,
                           "effectifs": v, "phrase": ph, "source": "edgar_recent"})
        if (k + 1) % 500 == 0:
            print("  %d / %d, %d trouvés" % (k + 1, len(taches), len(lignes)), flush=True)
    return pd.DataFrame(lignes)


def manquants(ciks, debut="2012-01-01", fin="2019-01-01"):
    """10-K de membres déposés entre debut et fin sans effectif (EDGAR-CORPUS incomplet ou tournure non lue)."""
    import telecharger_10k_recents as t10
    e = pd.read_parquet(SORTIE)
    avec = set(zip(e["cik"], e["annee"]))
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    out = set()
    for c in ciks:
        for r in t10.blocs_depots(z, c):
            for i, f in enumerate(r["form"]):
                if f in ("10-K", "10-KT") and debut <= r["filingDate"][i] < fin:
                    an = int(r["reportDate"][i][:4]) if r["reportDate"][i] else int(r["filingDate"][i][:4]) - 1
                    if (c, an) not in avec:
                        out.add(r["accessionNumber"][i])
    return out


def main(mode="tout"):
    from extraire_notes_liens import ciks_membres
    from lazy_prices import dates_10k
    ciks = ciks_membres()
    parts = []
    if mode in ("corpus", "tout"):
        parts.append(corpus(ciks))
        parts[-1].to_parquet(SORTIE.replace(".parquet", "_corpus.parquet"), index=False)
    elif os.path.exists(SORTIE.replace(".parquet", "_corpus.parquet")):
        parts.append(pd.read_parquet(SORTIE.replace(".parquet", "_corpus.parquet")))
    if mode in ("recents", "tout"):
        parts.append(recents(ciks))
        parts[-1].to_parquet(SORTIE.replace(".parquet", "_recents.parquet"), index=False)
    elif os.path.exists(SORTIE.replace(".parquet", "_recents.parquet")):
        parts.append(pd.read_parquet(SORTIE.replace(".parquet", "_recents.parquet")))
    # complément (29/11/2026) : 10-K 2012-2018 sans effectif (2 049 dépôts, 416 sociétés au premier passage)
    pc = SORTIE.replace(".parquet", "_complement.parquet")
    if mode == "complement":
        acc = manquants(ciks)
        print("complément : %d 10-K 2012-2018 sans effectif" % len(acc), flush=True)
        x = recents(ciks, depuis="2012-01-01", accs=acc, sortie=pc)
        x["source"] = "edgar_complement"
        x.to_parquet(pc, index=False)
    if os.path.exists(pc):
        parts.append(pd.read_parquet(pc))
    # D5 hors ligne : toutes les sections d'EDGAR-CORPUS pour les sociétés-années restées vides
    pt = SORTIE.replace(".parquet", "_corpus_tout.parquet")
    if mode == "corpus_tout":
        deja = set()
        for x in parts:
            deja |= set(zip(x["cik"].astype(int), x["annee"].astype(int)))
        x = corpus_tout(ciks, deja)
        x.to_parquet(pt, index=False)
        print("corpus, toutes sections : %d sociétés-années ajoutées" % len(x), flush=True)
    if os.path.exists(pt):
        parts.append(pd.read_parquet(pt))
    d = pd.concat(parts, ignore_index=True)
    # recouvrement 2019–2020 : contrôle, puis on garde EDGAR récent (texte complet, mieux découpé)
    if "depot" in d and {"edgar_corpus", "edgar_recent"} <= set(d["source"]):
        p = d.pivot_table(index=["cik", "annee"], columns="source", values="effectifs", aggfunc="first").dropna()
        if len(p):
            print("recouvrement : %d sociétés-années, accord à 5 %% près : %.0f %%" % (
                len(p), 100 * ((p["edgar_corpus"] / p["edgar_recent"] - 1).abs() <= 0.05).mean()), flush=True)
    # priorité : 10-K récent (texte complet), puis complément 2012-2018, puis EDGAR-CORPUS
    rang = {"edgar_recent": 0, "edgar_complement": 1, "edgar_corpus": 2, "edgar_corpus_tout": 3}
    d = d.assign(_r=d["source"].map(rang).fillna(3)).sort_values("_r").drop_duplicates(["cik", "annee"]).drop(columns="_r")
    dates = dates_10k(set(d["cik"]))
    if "depot" not in d:
        d["depot"] = None
    d["depot"] = [pd.Timestamp(x) if isinstance(x, str) and x else pd.Timestamp(dates[(c, a)]) if (c, a) in dates
                  else pd.Timestamp(a, 12, 31) + pd.Timedelta(days=100)
                  for c, a, x in zip(d["cik"], d["annee"], d["depot"])]
    d.to_parquet(SORTIE, index=False)
    print("total : %d sociétés-années, %d sociétés ; années %d → %d" % (len(d), d["cik"].nunique(), d["annee"].min(),
                                                                       d["annee"].max()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tout")
