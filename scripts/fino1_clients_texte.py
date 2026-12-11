"""D1 (plan/10) : clients et fournisseurs nommés dans le TEXTE des 10-K (Item 1 et Item 7), confirmés par Fino1.

Les Notes XBRL ne captent que les clients balisés (MajorCustomers) ; beaucoup de 10-K écrivent en toutes lettres
« Wal-Mart Stores, Inc. accounted for approximately 15% of our net sales » ou « we rely on Intel as our sole supplier ».

Phase 1 (`candidats`, sans LLM) : EDGAR-CORPUS (disque T7, 1993 → 2020 ; section_1 et section_7) ; une phrase est
candidate si (a) elle nomme un AUTRE membre (dictionnaire des noms SEC actuels et anciens, ig/donnees/liens_nommes) et
(b) elle porte un indice de relation : pourcentage + ventes / chiffre d'affaires (client), ou « sole / single source /
supplier » (fournisseur). Sortie : donnees/derive/clients_texte_candidats.parquet.
Phase 2 (`fino1`) : Fino1 confirme le type (client / fournisseur / aucun), la part des ventes et une citation exacte
(DEC-48, vérifiée mot pour mot, et le nom de la cible doit figurer dans la citation). Datation : dépôt du 10-K
(dates_10k de lazy_prices). Sortie : donnees/derive/clients_texte.parquet.
Usage : python scripts/fino1_clients_texte.py candidats|fino1 [limite]
"""
import glob
import os
import re
import sys
import time

import numpy as np
import orjson
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

CORPUS = chemin("donnees", "brut", "edgar_corpus")
CANDIDATS = chemin("donnees", "derive", "clients_texte_candidats.parquet")
SORTIE = chemin("donnees", "derive", "clients_texte.parquet")
INDICE_CLIENT = re.compile(r"\d{1,2}(?:\.\d)?\s?%|percent", re.I)
VENTES = re.compile(r"\b(?:net sales|sales|revenues?|net revenues?|accounted for|largest customers?|customers?)\b", re.I)
INDICE_FOURN = re.compile(r"\bsole(?:[- ]source)?\b|single[- ]source|\bsuppl(?:y|ier|iers)\b|\bmanufactured (?:for us )?by\b|"
                          r"\bfoundr(?:y|ies)\b|\bdepend(?:s|ent)? (?:on|upon)\b", re.I)
PHRASES = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
# clés de noms trop communes pour être cherchées seules dans un texte libre
GENERIQUES = {"GENERAL", "AMERICAN", "UNITED", "NATIONAL", "FIRST", "INTERNATIONAL", "GLOBAL", "STANDARD", "PACIFIC",
              "SOUTHERN", "CENTURY", "CONTINENTAL", "TARGET", "APPLE", "VISA", "BALL", "GAP", "HUMANA", "MASCO", "ALCOA",
              "BRANDS", "SQUARE", "BLOCK", "BOOKING", "DISCOVERY", "STRIVE", "ROCKY", "FOSSIL", "PROGRESSIVE", "CROWN",
              "ENERGY", "SEALED", "MARATHON", "PIONEER", "HARRIS", "UNION", "PEOPLES", "REGIONS", "EQUITY", "COMMERCE",
              "SOUTHWEST", "ALLEGHENY", "EXPEDITORS", "GENUINE", "INTUITIVE", "PUBLIC", "XCEL", "ROSS", "LEGGETT"}


def mot_seul_valide(k, phrase):
    """Un nom d'un seul mot doit apparaître avec une majuscule dans le texte d'origine ; un mot courant
    (GENERIQUES) doit en plus être suivi d'une forme juridique (« Square, Inc. », « Target Corporation »)."""
    if not re.search(r"\b" + re.escape(k[0]) + re.escape(k[1:].lower()) + r"\b|\b" + re.escape(k) + r"\b", phrase):
        return False
    if k in GENERIQUES:
        return bool(re.search(r"\b" + re.escape(k) + r"\W{0,3}\s*(?:Inc|Corp|Corporation|Company|Co\b|Stores|Ltd|plc|"
                              r"Holdings|Group)", phrase, re.I))
    return True


LEGAUX = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "COMPANIES", "LTD", "PLC", "LLC", "LP", "HOLDINGS", "HOLDING",
          "GROUP", "THE", "DE", "COM", "NV", "SA", "AG", "NEW", "OF", "AND", "INCORPORATED", "DEL", "MD", "NY", "PA", "OH"}


def table_noms(ciks, depuis="2004-01-01"):
    """clé de nom → [(CIK, première année, dernière année)] pour le TEXTE LIBRE. Chaque nom n'est valable que pendant
    qu'il était porté (anciens noms : `from` → `to` des submissions SEC ; nom actuel : depuis la fin du dernier ancien
    nom) : « Coherent » en 2008 n'est pas Coherent Corp (nom d'II-VI depuis 2022), « Grace » n'est plus Sealed Air
    après 1998. Une clé d'un seul mot seulement si le nom d'origine n'a qu'un mot significatif (« L Brands »)."""
    import zipfile
    from ig.donnees import liens_nommes as ln
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    presents = set(z.namelist())
    out = {}
    for c in ciks:
        f = "CIK%010d.json" % int(c)
        if f not in presents:
            continue
        j = orjson.loads(z.read(f))
        anciens = j.get("formerNames", [])
        fin_anciens = max([x.get("to") or "1900" for x in anciens], default="1900")
        noms = [(j.get("name"), int(fin_anciens[:4]) - 1, 2100)]
        noms += [(x.get("name"), int((x.get("from") or "1900")[:4]) - 1, int((x.get("to") or "2100")[:4]) + 1)
                 for x in anciens if (x.get("to") or "9999") >= depuis]
        for n, a_, b_ in noms:
            if not n:
                continue
            k = ln.cle(n)
            if len(k.replace(" ", "")) < 5:
                continue
            if " " not in k and len([w for w in re.findall(r"[A-Za-z0-9]+", n.split("/")[0].upper())
                                     if w not in LEGAUX]) > 1:
                continue          # mot significatif retiré par cle() : « L Brands », « Limited Brands » → « BRANDS »
            out.setdefault(k, []).append((int(c), a_, b_))
    return out


def cible(table, k, annee):
    """CIK unique portant le nom `k` en `annee`, sinon None (inconnu à cette date ou ambigu)."""
    v = {c for c, a_, b_ in table.get(k, []) if a_ <= annee <= b_}
    return next(iter(v)) if len(v) == 1 else None


def noms_dans(phrase, table, annee, longueur_max=6):
    """CIK des membres nommés dans la phrase (n-grammes de mots, clé normalisée)."""
    from ig.donnees import liens_nommes as ln
    mots = ln.cle(phrase).split()
    vus = {}
    for n in range(longueur_max, 0, -1):
        for i in range(len(mots) - n + 1):
            k = " ".join(mots[i:i + n])
            if k in table:
                if n == 1 and not mot_seul_valide(k, phrase):
                    continue
                c = cible(table, k, annee)
                if c is not None:
                    vus.setdefault(c, k)
    return vus


def candidats(limite=None):
    from extraire_notes_liens import ciks_membres
    ciks = ciks_membres()
    table = table_noms(ciks)
    lignes = []
    fichiers = sorted(glob.glob(os.path.join(CORPUS, "*", "*.jsonl")))
    for f in fichiers:
        an = int(os.path.basename(os.path.dirname(f)))
        if an < 2004:
            continue
        n0 = len(lignes)
        with open(f, "rb") as fh:
            for ligne in fh:
                m = re.match(rb'\{"filename":"(\d+)_', ligne[:40])
                if not m or int(m.group(1)) not in ciks:
                    continue
                d = orjson.loads(ligne)
                if not d.get("year"):
                    continue
                cik = int(m.group(1))
                for sec in ("section_1", "section_7"):
                    for ph in PHRASES.split(d.get(sec) or ""):
                        if len(ph) > 1200 or len(ph) < 30:
                            continue
                        client = INDICE_CLIENT.search(ph) and VENTES.search(ph)
                        fourn = INDICE_FOURN.search(ph)
                        if not (client or fourn):
                            continue
                        for c2, k in noms_dans(ph, table, int(d["year"])).items():
                            if c2 != cik:
                                lignes.append({"cik": cik, "annee": int(d["year"]), "cik_cible": int(c2), "nom": k,
                                               "section": sec, "indice": "client" if client else "fournisseur",
                                               "phrase": re.sub(r"\s+", " ", ph)[:1200]})
        print("  %s : %d candidats" % (os.path.relpath(f, CORPUS), len(lignes) - n0), flush=True)
        if limite and len(lignes) >= int(limite):
            break
    c = pd.DataFrame(lignes).drop_duplicates(["cik", "annee", "cik_cible", "phrase"])
    c.to_parquet(CANDIDATS, index=False)
    print("candidats : %d phrases, %d paires (source, cible), %d sociétés sources ; client %d, fournisseur %d" % (
        len(c), c.groupby(["cik", "cik_cible"]).ngroups, c["cik"].nunique(), (c["indice"] == "client").sum(),
        (c["indice"] == "fournisseur").sum()))


NOTES = chemin("donnees", "brut", "sec_notes")
CANDIDATS_NOTES = chemin("donnees", "derive", "clients_notes_candidats.parquet")
SORTIE_NOTES = chemin("donnees", "derive", "clients_notes.parquet")
# blocs de texte des notes (txt.tsv des Notes Data Sets) où les 10-K nomment clients et fournisseurs
TAGS_NOTES = re.compile(r"Concentration|Segment|Revenue|SignificantAccountingPolic|NatureOf|OrganizationConsolidation|"
                        r"Commitments|RelatedPart|MajorCustomer|Supplier|Collaborat", re.I)


def candidats_notes(depuis="2009q1"):
    """E14 / D1 prolongé (29/11) : mêmes règles que `candidats` sur le TEXTE des notes des 10-K (txt.tsv, 2009 →),
    qui couvre aussi 2021-2026 (EDGAR-CORPUS s'arrête en 2020). Datation : acceptation du 10-K (sub.tsv)."""
    import csv
    import io
    import zipfile
    from extraire_notes_liens import ciks_membres
    csv.field_size_limit(10 ** 9)
    ciks = ciks_membres()
    table = table_noms(ciks)
    lignes = []
    for f in sorted(glob.glob(os.path.join(NOTES, "*_notes*.zip"))):
        q = os.path.basename(f)[:6]
        if q < depuis:
            continue
        n0 = len(lignes)
        with zipfile.ZipFile(f) as z:
            sub = pd.read_csv(z.open("sub.tsv"), sep="\t", usecols=["adsh", "cik", "form", "accepted", "fy"],
                              dtype=str)
            sub = sub[sub["form"].isin(["10-K", "10-K/A", "10-KT"]) & sub["cik"].astype(int).isin(ciks)]
            info = {a: (int(c), str(acc)[:10], fy) for a, c, acc, fy in zip(sub["adsh"], sub["cik"], sub["accepted"],
                                                                           sub["fy"])}
            with z.open("txt.tsv") as fh:
                lecteur = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="ignore"), delimiter="\t",
                                     quoting=csv.QUOTE_NONE)
                tete = next(lecteur)
                i_a, i_t, i_v = tete.index("adsh"), tete.index("tag"), tete.index("value")
                vus = set()
                for row in lecteur:
                    if len(row) <= i_v or row[i_a] not in info or not TAGS_NOTES.search(row[i_t]):
                        continue
                    cik, acc, fy = info[row[i_a]]
                    texte = re.sub(r"<[^>]+>|&#\d+;|&\w+;", " ", row[i_v])
                    an = int(acc[:4])
                    for ph in PHRASES.split(texte):
                        ph = re.sub(r"\s+", " ", ph).strip()
                        if len(ph) > 1200 or len(ph) < 30 or (row[i_a], ph) in vus:
                            continue
                        vus.add((row[i_a], ph))
                        client = INDICE_CLIENT.search(ph) and VENTES.search(ph)
                        fourn = INDICE_FOURN.search(ph)
                        if not (client or fourn):
                            continue
                        for c2, k in noms_dans(ph, table, an).items():
                            if c2 != cik:
                                lignes.append({"cik": cik, "annee": an, "acceptation": acc, "adsh": row[i_a],
                                               "cik_cible": int(c2), "nom": k, "section": row[i_t],
                                               "indice": "client" if client else "fournisseur", "phrase": ph})
        print("  %s : %d candidats" % (q, len(lignes) - n0), flush=True)
        pd.DataFrame(lignes).to_parquet(CANDIDATS_NOTES, index=False)
    c = pd.DataFrame(lignes).drop_duplicates(["cik", "annee", "cik_cible", "phrase"])
    c.to_parquet(CANDIDATS_NOTES, index=False)
    print("candidats (notes) : %d phrases, %d paires, %d sociétés sources ; années %d → %d" % (
        len(c), c.groupby(["cik", "cik_cible"]).ngroups, c["cik"].nunique(), c["annee"].min(), c["annee"].max()))


VERSION = "v1"
TYPES = ["customer", "supplier", "competitor", "partner", "none"]
SCHEMA = {"type": "object", "properties": {
    "relation": {"type": "string", "enum": TYPES},
    "part_ventes_pct": {"type": ["number", "null"]}, "citation": {"type": ["string", "null"]}},
    "required": ["relation", "part_ventes_pct", "citation"]}
SYSTEME = ("You read one sentence from a company's annual report (10-K). Answer in JSON. Every value must be supported "
           "by a citation copied EXACTLY from the sentence. If the sentence does not state it, answer null.")
PROMPT = """Sentence from the 10-K of the reporting company:
\"\"\"{phrase}\"\"\"

Question: what is {nom} to the reporting company, according to THIS sentence only?
- relation: one of {types}. "customer" = {nom} buys from the reporting company (e.g. "{nom} accounted for 12% of our
  net sales"); "supplier" = the reporting company buys from or depends on {nom}; "none" if {nom} is only mentioned
  (example, comparison, former owner, list of index members).
- part_ventes_pct: for a customer, the share of the reporting company's sales or revenues attributed to {nom} in this
  sentence (12 for "12%"), else null.
- citation: the exact words of the sentence that state the relation; they must contain the name {nom}."""
POURCENT = re.compile(r"(\d{1,2}(?:\.\d+)?)\s?(?:%|percent)", re.I)


def motif_nom(nom):
    """Clé (« WAL MART STORES ») → motif sur le texte brut (« Wal-Mart Stores », « Wal Mart »)."""
    corps = r"[\W_]*(?:(?:and|&)[\W_]*)?".join(re.escape(w) for w in nom.split())
    return corps + r"(?:,?\s+(?:Inc|Corp|Corporation|Company|Co|Ltd|plc|LLC|Stores|N\.V|S\.A)\b\.?)*(?:\s*\([^)]{0,30}\))?"


# formes juridiques étrangères : « Merck KGaA » n'est pas Merck & Co (D2 du 30/11/2026, Catalent) ; casse respectée
ETRANGERES = re.compile(r"^,?\s*(KGaA|AG|GmbH|S\.A\.?|N\.V\.?|SE|S\.p\.A\.?|A/S|Oyj|K\.K\.?|B\.V\.?|S\.A\.S\.?)(?![\w])")


def homonyme_etranger(citation, nom, nom_sec):
    """Vrai si TOUTES les mentions du nom dans la citation portent une forme juridique étrangère absente du nom SEC de
    la cible (« Merck KGaA » ≠ MERCK & CO ; « LyondellBasell N.V. » = LYONDELLBASELL INDUSTRIES N.V. reste valide)."""
    if not nom_sec:
        return False
    jetons = set(re.findall(r"[A-Z]+", re.sub(r"[./]", "", nom_sec.upper())))
    cor = r"[\W_]*(?:(?:and|&)[\W_]*)?".join(re.escape(w) for w in nom.split())
    vus = [m.end() for m in re.finditer(cor, citation or "", re.I)]
    if not vus:
        return False
    etr = 0
    for fin in vus:
        m = ETRANGERES.match((citation or "")[fin:fin + 15])
        if m and re.sub(r"[^A-Z]", "", m.group(1).upper()) not in jetons:
            etr += 1
    return etr == len(vus)


def sens(rel, citation, phrase, nom, nom_sec=""):
    """Relation décidée par la GRAMMAIRE de la citation ; Fino1 ne sert qu'à écarter les simples mentions (« none ») et
    à fournir la citation. Test manuel du 29/11 (67 liens, 14 faux avec le seul jugement de Fino1) : sens inversé
    (« engine supplier to PACCAR », « depend on Pfizer as the source of our revenues »), listes de concurrents
    (« companies supply Linux, including Red Hat »), sources de données (« according to Nielsen »)."""
    n = motif_nom(nom)
    t = citation or ""
    if re.search(r"\bcompet|\bacqui|\bmerg|\bspin|\bsubsidiar(?:y|ies) of\b|according to|\bdata\b|\bsurvey|"
                 r"\bjoint venture", phrase, re.I):
        return None
    if homonyme_etranger(citation, nom, nom_sec):
        return None
    # « suppliers, the largest of which, Pfizer, accounted for 13 % of revenue » : la liste décide du sens, pas le %
    # (D2 du 30/11/2026 : Cardinal Health → Pfizer lu en client) ; cherché dans la PHRASE (citation parfois tronquée)
    # mot-clé le PLUS PROCHE (aucun autre entre les deux) : « buy from suppliers and sell to customers, the largest of
    # which is X » → client (relecture du 30/11)
    cle_ = r"(?:customers?|clients?|tenants?|suppliers?|vendors?)"
    m = re.search(r"\b(" + cle_[3:-1] + r")\b(?:(?!\b" + cle_ + r"\b)[^.;]){0,60}?\b(?:largest|biggest|most "
                  r"significant|principal)\s+of\s+(?:which|whom)\s*,?\s*(?:(?:is|was|being)\s+)?" + n, phrase, re.I)
    if m:
        return "supplier" if m.group(1).lower().startswith(("suppl", "vend")) else "customer"
    vers = any(re.search(m, t, re.I) for m in (
        r"\b(?:suppliers?|vendors?|providers?|sell(?:s|ing)?|sold|suppl(?:y|ies|ied)|provid(?:e|es|ed|ing)|ship(?:s|ped)?)"
        r"\b(?:\s+[\w-]+){0,5}\s+to\s+(?:[\w-]+\s+){0,2}" + n,
        r"\b(?:sales|revenues?|billings)\s+(?:[\w-]+\s+){0,4}(?:to|from)\s+(?:[\w-]+\s+){0,2}" + n,
        n + r"[^.;]{0,150}\b(?:accounted|represented|constituted|comprised|amounted|totaled|were|was)\b[^.;]{0,120}"
            r"(?:%|percent)[^.;]{0,80}\b(?:sales|revenues?)\b",
        r"(?:%|percent)[^.;]{0,60}\b(?:sales|revenues?)\b[^.;]{0,40}\b(?:to|from)\s+(?:[\w-]+\s+){0,2}" + n,
        n + r"[^.;]{0,60}\b(?:our|the company.s|its)\s+(?:[\w-]+\s+){0,2}(?:customers?|clients?)\b",
        r"\b(?:customers?|clients?)\b[^.;]{0,60}" + n))
    depuis = any(re.search(m, t, re.I) for m in (
        r"\b(?:purchase[sd]?|purchasing|buy|bought|source[sd]?|obtain(?:s|ed)?|procure[sd]?)\b(?:\s+[\w-]+){0,6}\s+"
        r"from\s+(?:[\w-]+\s+){0,2}" + n,
        r"\b(?:our|largest|key|principal|major|sole|single)\s+(?:[\w-]+\s+){0,2}suppliers?\b[^.;]{0,80}" + n,
        n + r"[^.;]{0,40}\b(?:is|as|was|are|remains)\s+(?:our|the|a|an)\s+(?:[\w-]+\s+){0,2}(?:sole|single|primary|"
            r"principal|main|largest|key|only)?\s*(?:suppliers?|sources? of supply|manufacturers?|foundry)\b",
        n + r"\s+(?:will\s+|to\s+)?(?:supplies|supply|manufactures|provides|produces)\b[^.;]{0,80}\b(?:us|our|the company)\b",
        r"\b(?:manufactured|produced|supplied|fabricated)\s+(?:for us\s+)?by\s+(?:[\w-]+\s+){0,2}" + n))
    if vers and not depuis:
        return "customer"
    if depuis and not vers:
        return "supplier"
    return None


def nom_dans(citation, nom):
    from ig.donnees import liens_nommes as ln
    return nom in ln.cle(citation or "")


def lire_fino1(limite=None, candidats_p=None, sortie_p=None):
    from ig.donnees import fino1
    if not fino1.disponible():
        sys.exit("Fino1 indisponible : lancer `ollama serve` et `ollama pull %s`" % fino1.MODELE)
    global SORTIE
    if sortie_p:
        SORTIE = sortie_p
    c = pd.read_parquet(candidats_p or CANDIDATS)
    # la société citant son propre prédécesseur (Alphabet → « Google ») n'est pas une relation
    pr = pd.read_csv(chemin("donnees", "brut", "sp500", "predecesseurs.csv"), comment="#")
    meme = {(int(a), int(b)) for a, b in zip(pr["cik_nouveau"], pr["cik_ancien"])}
    ope = pd.read_parquet(chemin("donnees", "derive", "contreparties_8k.parquet"))
    meme |= {(int(a), int(b)) for a, b in zip(ope.loc[ope["operation"], "cik"], ope.loc[ope["operation"], "cik_cible"])}
    meme |= {(b, a) for a, b in meme}
    c = c[[(int(a), int(b)) not in meme for a, b in zip(c["cik"], c["cik_cible"])]]
    # même famille de noms (Southern Co / Southern Co Gas, Coca-Cola / Coca-Cola Enterprises) : groupe, pas relation
    import zipfile
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    premier, nom_sec = {}, {}
    for k_ in set(c["cik"]) | set(c["cik_cible"]):
        try:
            nm = orjson.loads(z.read("CIK%010d.json" % int(k_)))["name"]
            nom_sec[int(k_)] = nm
            premier[int(k_)] = [w for w in re.findall(r"[A-Z0-9]+", nm.upper()) if w not in LEGAUX and len(w) > 1]
        except KeyError:
            premier[int(k_)] = []
    # nom de l'une entièrement inclus dans celui de l'autre (Southern Co / Southern Co Gas) ; pas « même premier mot »
    # (General Electric / General Motors, American Express / American Airlines : relations réelles)
    c = c[[not (premier[int(a)] and premier[int(b)] and (set(premier[int(a)]) <= set(premier[int(b)]) or
                                                          set(premier[int(b)]) <= set(premier[int(a)])))
           for a, b in zip(c["cik"], c["cik_cible"])]]
    seul = ~c["nom"].str.contains(" ")
    c = c[~seul | c.apply(lambda r: mot_seul_valide(r["nom"], r["phrase"]), axis=1)]
    # une phrase par (source, cible, année, type d'indice) : la plus courte suffit en général ; on garde les 2 premières
    c = c.assign(n=c["phrase"].str.len()).sort_values("n").groupby(["cik", "cik_cible", "annee", "indice"]).head(2)
    # 29/11 (vitesse) : toutes les 1res phrases d'abord ; la 2de n'est lue que si la 1re n'a pas confirmé le lien
    c["rang"] = c.groupby(["cik", "cik_cible", "annee", "indice"]).cumcount()
    c = c.sort_values(["rang", "n"])
    confirmes = set()
    if limite:
        c = c.head(int(limite))
    print("phrases à lire : %d" % len(c), flush=True)
    lignes, t0 = [], time.time()
    for k, r in enumerate(c.itertuples()):
        groupe = (int(r.cik), int(r.cik_cible), int(r.annee), r.indice)
        if r.rang > 0 and groupe in confirmes:
            continue
        nom = r.nom.title()
        rep = fino1.demander("clients_texte", VERSION, (int(r.cik), int(r.cik_cible), int(r.annee), r.phrase[:200]),
                             PROMPT.format(phrase=r.phrase, nom=nom, types=", ".join(TYPES)), SCHEMA,
                             systeme=SYSTEME, num_ctx=2048, max_tokens=200) or {}
        rel, cit = rep.get("relation"), rep.get("citation")
        ok = rel in ("customer", "supplier") and fino1.verifier(cit, r.phrase) and nom_dans(cit, r.nom)
        if ok:
            rel = sens(rel, cit, r.phrase, r.nom, nom_sec.get(int(r.cik_cible), ""))
            ok = rel is not None
        part = rep.get("part_ventes_pct")
        if not (ok and rel == "customer" and isinstance(part, (int, float)) and 0 < part <= 100 and
                any(abs(float(x) - part) < 0.01 for x in POURCENT.findall(cit or ""))):
            part = np.nan
        # part d'un GROUPE de clients (« top five customers… 45 % », « collectively », « respectively » avec plusieurs
        # parts) : pas la part de la cible seule (test du 29/11 : Motorola → Comcast, FICO → Equifax)
        if np.isfinite(part) if isinstance(part, float) else part is not None:
            if re.search(r"\b(?:aggregate|collectively|combined|together|in total|top\s+\w+\s+customers|"
                         r"largest\s+\w+\s+customers)\b", cit or "", re.I) or \
                    (re.search(r"\brespectively\b", cit or "", re.I) and len(POURCENT.findall(cit or "")) > 1):
                part = np.nan
            # « 87 % of our revenues from BlackRock were attributable to ETF fees » : part DES revenus venant de la
            # cible, pas part de la cible dans les ventes (D2 du 30/11/2026, MSCI)
            elif re.search(r"(?:%|percent)[^.;]{0,40}\bof\s+(?:(?:our|the|its|total|net)\s+)*(?:revenues?|sales)\s+"
                           r"(?:from|to|with)\s+(?:[\w-]+\s+){0,2}" + motif_nom(r.nom) + r"[^.;]{0,40}\b(?:were|was|is|"
                           r"are)\s+(?:attributable|derived|related|generated|due)\b", cit or "", re.I):
                part = np.nan
        if ok:
            confirmes.add(groupe)
        lignes.append({"cik": int(r.cik), "cik_cible": int(r.cik_cible), "annee": int(r.annee), "indice": r.indice,
                       "relation": rel if ok else None, "part_ventes_pct": part, "citation": cit if ok else None,
                       "phrase": r.phrase, "repondu": bool(rep),
                       "acceptation": getattr(r, "acceptation", None)})
        if (k + 1) % 200 == 0:
            d = pd.DataFrame(lignes); d.to_parquet(SORTIE, index=False)
            print("  %d / %d lues (%.1f s / phrase) ; confirmées %d" % (k + 1, len(c), (time.time() - t0) / (k + 1),
                                                                      d["relation"].notna().sum()), flush=True)
    d = pd.DataFrame(lignes); d.to_parquet(SORTIE, index=False)
    print("fini : %d phrases ; client %d (dont part connue %d), fournisseur %d" % (
        len(d), (d["relation"] == "customer").sum(), d["part_ventes_pct"].notna().sum(),
        (d["relation"] == "supplier").sum()))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "candidats"
    if mode == "candidats":
        candidats(sys.argv[2] if len(sys.argv) > 2 else None)
    elif mode == "fino1":
        lire_fino1(sys.argv[2] if len(sys.argv) > 2 else None)
    elif mode == "candidats_notes":
        candidats_notes()
    elif mode == "fino1_notes":
        lire_fino1(sys.argv[2] if len(sys.argv) > 2 else None, CANDIDATS_NOTES, SORTIE_NOTES)
