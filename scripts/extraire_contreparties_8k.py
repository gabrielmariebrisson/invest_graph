"""Contreparties nommées dans les textes des 8-K « accord important » (item 1.01) et « nouvelle dette » (item 2.03).

Sans LLM : dans la seule section de l'item (du titre « Item 1.01 » / « Item 2.03 » au titre d'item suivant), on cherche
le nom d'une entreprise du panneau (noms SEC actuels et anciens, alias bancaires de liens_nommes.py), en mots entiers,
avec la même normalisation que les Notes. La société déposante et ses noms ne comptent pas.
- contrepartie banque (code SIC 6000–6299 ou alias bancaire) → prêteur ou agent du crédit (colonne banques_preteuses) ;
- sinon → contrepartie d'un contrat important (arête « contrats », plan/09 §4).
Datation : acceptation du 8-K. Sortie : donnees/derive/contreparties_8k.parquet
(cik, cik_cible, acc, acceptation, item, nom, banque).
"""
import gzip
import os
import re
import sys
import zipfile
from multiprocessing import Pool

import orjson
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import liens_nommes as ln  # noqa: E402

TITRE = re.compile(r"\bITEM\s+(\d\.\d\d)\b")
# opération sur le capital (fusion, rachat, offre publique, scission) : un ÉVÉNEMENT, pas un lien commercial durable
# (audit v5 P5 : Centene → WellCare, Chevron → Occidental, Corteva → DuPont)
OPERATION = re.compile(r"plan of merger|merger agreement|agreement and plan of|business combination|tender offer|"
                       r"to acquire all|acquisition of all|separation and distribution|spin[- ]?off|plan of arrangement|"
                       r"stock purchase agreement|share purchase agreement|will merge|be merged", re.I)
# formes juridiques : un nom d'UN seul mot doit en être suivi (« Target Corporation », pas « the target »)
JURIDIQUE = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "COMPANIES", "LLC", "LP", "PLC", "LTD",
             "LIMITED", "NA", "N", "AG", "SA", "NV", "HOLDINGS", "HOLDING", "BANCORP", "GROUP"}
# cités dans les accords de crédit sans être des contreparties : agences de notation, indices, bourses
EXCLUS = {"S P GLOBAL", "MCGRAW HILL FINANCIAL", "MCGRAW HILL", "MOODY S", "MOODYS", "MARKIT", "IHS MARKIT", "MSCI",
          "DOW JONES", "FITCH", "NASDAQ", "NASDAQ OMX", "CBOE", "CBOE GLOBAL MARKETS", "INTERCONTINENTAL EXCHANGE",
          "CME", "NYSE EURONEXT", "FACTSET RESEARCH SYSTEMS", "VERISK ANALYTICS", "EQUIFAX", "TRANSUNION", "BRANDS",
          "MCGRAW HILL COMPANIES"}
_D = {}


# RÔLE d'une banque citée (section C lot 5, 08/12/2026 : 21 banques prêteuses justes sur 44 ; souscripteur « underwriting
# agreement with Citigroup Global Markets », trustee d'indenture, couverture d'une obligation convertible, co-défendeur
# d'un règlement Visa) : prêteuse seulement si le contexte (30 mots autour du nom) parle de crédit, et jamais si la
# banque y est désignée par un autre rôle
PRET = re.compile(r"CREDIT AGREEMENT|CREDIT FACILIT|LOAN AGREEMENT|TERM LOAN|REVOLVING|LENDER|ADMINISTRATIVE AGENT|"
                  r"BORROW|LETTER OF CREDIT|BRIDGE FACILIT|COMMITMENT LETTER")
AUTRE = re.compile(r"UNDERWRIT|TRUSTEE|INDENTURE|DEALER|INITIAL PURCHASER|PLACEMENT AGENT|SALES AGENT|FORWARD SALE|"
                   r"EQUITY DISTRIBUTION|CALL SPREAD|CAPPED CALL|HEDGE|SETTLEMENT|PLAINTIFF|DEFENDANT|ESCROW|DEPOSITARY|"
                   r"REMARKETING|REPRESENTATIVES OF THE SEVERAL")


def role_preteur(mots, i, n):
    """True si la banque citée aux mots[i:i+n] est prêteuse (crédit), d'après les 30 mots autour."""
    ctx = " ".join(mots[max(0, i - 30):i + n + 30])
    return bool(PRET.search(ctx)) and not AUTRE.search(ctx)


def dictionnaire():
    """clé normalisée → (cik, banque?) ; clés d'un seul mot générique ou trop courtes exclues."""
    from extraire_notes_liens import ciks_membres
    ciks = ciks_membres()
    d = ln.dictionnaire(ciks)
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    noms = set(z.namelist())
    sic = {}
    for c in set(v for v in d.values() if v):
        f = "CIK%010d.json" % c
        if f in noms:
            try:
                sic[c] = int(orjson.loads(z.read(f)).get("sic") or 0)
            except ValueError:
                sic[c] = 0
    alias_banques = {ln.cle(a) for a, b in ln.ALIAS.items() if b and re.search(
        r"BANK|CHASE|CITI|FARGO|GOLDMAN|MORGAN|BANCORP|KEYCORP|REGIONS|COMERICA|ZIONS|TRUST|MELLON|STATE STREET|"
        r"SVB|FIRST REPUBLIC|HUNTINGTON|FIFTH THIRD|PNC|M T|TRUIST|SUNTRUST|CAPITAL ONE|CITIZENS", b)}
    out = {}
    for k, c in d.items():
        if not c:
            continue
        mots = k.split()
        if len(mots) == 1 and (k in ln.GENERIQUES or len(k) < 6):
            continue
        out[k] = (int(c), 6000 <= sic.get(c, 0) <= 6299 or k in alias_banques)
    return out


def _init(d):
    _D["d"] = d
    _D["n_max"] = max(len(k.split()) for k in d)


def sections(texte, items):
    t = texte.upper()
    pos = [(m.start(), m.group(1)) for m in TITRE.finditer(t)]
    out = []
    for q, (p, it) in enumerate(pos):
        if it in items:
            fin = pos[q + 1][0] if q + 1 < len(pos) else min(len(t), p + 20000)
            out.append((it, texte[p:min(fin, p + 20000)]))
    return out


def un_depot(args):
    cik, acc, acceptation, items = args
    f = chemin("donnees", "brut", "sec_8k", str(cik), acc + ".txt.gz")
    if not os.path.exists(f):
        return []
    try:
        texte = gzip.open(f, "rt", errors="ignore").read()
    except (OSError, EOFError):
        return []
    d, n_max = _D["d"], _D["n_max"]
    res = []
    vus = set()
    for it, s_ in sections(texte, items):
        operation = bool(OPERATION.search(s_))
        mots = re.sub(r"[^A-Za-z0-9 ]", " ", s_).upper().split()
        for i in range(len(mots)):
            for n in range(n_max, 0, -1):
                if i + n > len(mots):
                    continue
                k = " ".join(mots[i:i + n])
                v = d.get(k)
                if not v or v[0] == cik or k in EXCLUS:
                    continue
                if n == 1 and (i + 1 >= len(mots) or mots[i + 1] not in JURIDIQUE):
                    continue
                if (v[0], it) not in vus:
                    vus.add((v[0], it))
                    res.append((cik, v[0], acc, acceptation, it, k, v[1], operation,
                                v[1] and role_preteur(mots, i, n)))
                break
    return res


def main(items=("1.01", "2.03"), sortie="contreparties_8k.parquet"):
    """Par défaut : 1.01 et 2.03 → contreparties_8k.parquet (colonnes banques, arête contrats). DEC-84 : items 1.02
    (fin d'un accord) et 2.01 (acquisition ou cession réalisée) → contreparties_8k_evenements.parquet (arêtes
    événement), fichier séparé pour ne rien changer aux colonnes existantes."""
    items = set(items)
    h = pd.read_parquet(chemin("donnees", "derive", "huit_k_index.parquet"))
    it = h["items"].fillna("").astype(str)
    h = h[it.str.contains("|".join(r"\b%s\b" % re.escape(x) for x in sorted(items)))]
    taches = [(int(r.cik), r.acc, r.acceptation, {x.strip() for x in str(r.items).split(",")} & items)
              for r in h.itertuples()]
    d = dictionnaire()
    print("8-K à lire : %d ; noms : %d" % (len(taches), len(d)), flush=True)
    lignes = []
    with Pool(max(2, os.cpu_count() - 2), initializer=_init, initargs=(d,)) as pool:
        for k, r in enumerate(pool.imap_unordered(un_depot, taches, chunksize=50)):
            lignes.extend(r)
            if k % 5000 == 0:
                print("  %d / %d, %d mentions" % (k, len(taches), len(lignes)), flush=True)
    out = pd.DataFrame(lignes, columns=["cik", "cik_cible", "acc", "acceptation", "item", "nom", "banque", "operation",
                                        "preteur"])
    out.to_parquet(chemin("donnees", "derive", sortie), index=False)
    print("total : %d mentions ; banques %d ; contrats %d dont opérations (fusion, rachat, scission) %d" % (
        len(out), out["banque"].sum(), (~out["banque"]).sum(), (~out["banque"] & out["operation"]).sum()))
    print(out[~out["banque"]].groupby("nom").size().sort_values().tail(30).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "evenements":
        main(("1.02", "2.01"), "contreparties_8k_evenements.parquet")
    else:
        main()
