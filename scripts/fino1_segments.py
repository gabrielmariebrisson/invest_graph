"""Fino1 classe chaque segment déclaré (Notes SEC, axe BusinessSegments) dans un des 49 secteurs Fama-French, pour la
somme des parties (plan/09 §3.2, T-07 ; BASES_MANQUANTES §2.8).

Entrée : paires (cik, nom du membre XBRL) de notes_segments.parquet, hors « Corporate / Eliminations / Other ».
Prompt : nom de la société (SEC), son secteur FF49 (code SIC), nom du segment (CamelCase découpé). Réponse contrainte
à la liste des 49 intitulés FF49 complets (v2 ; v1 par codes abrégés : contresens). Aucune date, aucun chiffre : rien à anonymiser côté marché, la tâche est une classification de
libellés. Repli si pas de réponse : secteur de la société.
Sortie : donnees/derive/fino1_segments.parquet (cik, membre, ff49, ff49_societe).
Usage : python scripts/fino1_segments.py [limite]
"""
import os
import re
import sys
import time
import zipfile

import orjson
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import fino1  # noqa: E402
from ig.donnees.entetes import ff49, sic_vers_ff49  # noqa: E402

VERSION = "segments-v5"   # v4 + précisions corrigées après le contrôle manuel D4 (29/11, 50 segments)
#   # v3 + description bornée à 6 mots (6,5 s → plus court) ; v3 contrôlée : ~5 erreurs / 110
# v1 : codes abrégés (Paper, Gold…) → contresens ; v2 : intitulés sans la liste dans le prompt → la contrainte complète
# le premier mot du modèle par l'intitulé de même préfixe (« Coatings » → Coal) ; v3 : liste dans le prompt, description
# libre de l'activité AVANT le choix
# segment géographique : pas une activité → secteur de la société, sans appel à Fino1
GEO = re.compile(r"\b(north|south|latin|central)?\s*america[sn]?\b|international|domestic|europe|emea|asia|pacific|"
                 r"apac|canada|china|japan|mexico|brazil|india|germany|france|united (states|kingdom)|\bu ?s\b|"
                 r"\buk\b|worldwide|foreign|regions?$|rest of (?:the )?world|\bother countries\b", re.I)


# noms sans contenu d'activité → secteur de la société, sans appel
GENERIQUE = re.compile(r"^(segment|product ?line|total|consolidated|aggregate|zz|reportable|operating|business)"
                       r"( ?segments?)?( ?(one|two|three|four|five|six|seven|eight|nine|ten|\d+))?$|^zz", re.I)
# précisions sur les intitulés FF49 trompeurs
PRECISIONS = {"Business Supplies": "paper, forest products, office supplies", "Trading": "asset management, brokers, "
              "financial services, investment", "Almost Nothing": "unclassifiable", "Shipping Containers":
              "metal and glass containers, packaging", "Petroleum and Natural Gas": "oil and gas exploration, production, "
              "refining", "Utilities": "electric and gas utilities, power generation, gas transmission",
              "Transportation": "railroads, trucking, airlines, shipping, pipelines", "Precious Metals": "gold and silver "
              "mining", "Defense": "weapons, ordnance", "Electronic Equipment": "semiconductors, electronic components, "
              "communication equipment", "Business Services": "IT services, consulting, data processing, advertising, "
              "staffing", "Consumer Goods": "household and personal care products, cosmetics", "Recreation":
              "toys, sporting goods, boats", "Entertainment": "film, TV, video games, casinos, theme parks",
              "Communication": "telecom carriers, cable, broadcasting", "Wholesale": "distribution, wholesale trade",
              "Retail": "stores, e-commerce, wholesale clubs, car dealerships", "Construction Materials": "cement, lumber, "
              "building products", "Chemicals": "chemicals, paints, coatings, industrial gases", "Steel Works Etc":
              "steel, iron and aluminum production", "Fabricated Products": "metal parts, cans, wire products",
              "Aircraft": "aircraft, aerospace, space systems, satellites", "Beer & Liquor": "beer, wine, spirits",
              "Candy & Soda": "soft drinks, bottled beverages, candy"}


def libelles49():
    f = chemin("donnees", "brut", "french", "Siccodes49.zip")
    txt = zipfile.ZipFile(f).read(zipfile.ZipFile(f).namelist()[0]).decode("latin-1")
    out = {}
    for ligne in txt.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\S+)\s+(.+?)\s*$", ligne)
        if m and not re.match(r"^\s*\d{4}-\d{4}", ligne):
            out[int(m.group(1))] = (m.group(2), m.group(3))
    return out


def decouper(membre):
    m = re.sub(r"(Segment|Member|Reportable|Operating)+_?$", "", membre)
    m = re.sub(r"([a-z])([A-Z])", r"\1 \2", m.replace("_", " "))
    return re.sub(r"\s+", " ", m).strip()


def main(limite=None, filtre=None):
    if not fino1.disponible():
        sys.exit("Fino1 indisponible")
    lib = libelles49()
    s = pd.read_parquet(chemin("donnees", "derive", "notes_segments.parquet"), columns=["axe", "membre", "cik"])
    s = s[(s["axe"] == "BusinessSegments")]
    s = s[~s["membre"].str.contains(r"Corporate|Elimination|Reconcil|Unallocated|AllOther|Other", case=False)]
    from ig.donnees.en_main import PSEUDO_SEGMENT
    s = s[~s["membre"].str.contains(PSEUDO_SEGMENT, case=False)]  # D4 bis (30/11) : totaux, entités juridiques
    paires = s.drop_duplicates(["cik", "membre"])[["cik", "membre"]]
    if limite:
        paires = paires.head(int(limite))
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    noms, sect = {}, {}
    table = ff49()
    for c in paires["cik"].astype(int).unique():
        try:
            j = orjson.loads(z.read("CIK%010d.json" % c))
            noms[c] = j.get("name") or ""
            sect[c] = sic_vers_ff49(float(j.get("sic") or "nan"), table)
        except (KeyError, ValueError):
            noms[c], sect[c] = "", 0
    if filtre:   # contrôle sur quelques sociétés (regex sur le nom SEC)
        paires = paires[[bool(re.search(filtre, noms[int(c)], re.I)) for c in paires["cik"]]]
    etiq = {k: lib[k][1] + (" (%s)" % PRECISIONS[lib[k][1]] if lib[k][1] in PRECISIONS else "") for k in lib}
    num_etiq = {etiq[k]: k for k in etiq}
    schema = {"type": "object", "properties": {"activite": {"type": "string"},
                                               "secteur": {"type": "string", "enum": [etiq[k] for k in sorted(lib)]}},
              "required": ["activite", "secteur"]}
    liste = "\n".join("- " + etiq[k] for k in sorted(lib))
    # précisions corrigées en v5 → intitulés touchés
    touches = {k for k in lib if lib[k][1] in ("Retail", "Construction Materials", "Chemicals", "Steel Works Etc",
                                                "Fabricated Products", "Aircraft", "Electronic Equipment", "Beer & Liquor",
                                                "Candy & Soda", "Wholesale", "Automobiles and Trucks", "Defense")}
    v4 = {}
    p4 = chemin("donnees", "derive", "fino1_segments_v4.parquet")
    if os.path.exists(p4):
        d4 = pd.read_parquet(p4)
        d4 = d4[d4["repondu"] & ~d4["geographique"]]
        v4 = {(int(a), b): (int(f), act) for a, b, f, act in zip(d4["cik"], d4["membre"], d4["ff49"], d4["activite"])}
    print("segments à classer : %d (dont relus par Fino1 au plus : %d)" % (len(paires), sum(
        1 for c_, m_ in zip(paires["cik"].astype(int), paires["membre"])
        if not ((c_, m_) in v4 and v4[(c_, m_)][0] not in touches and sect[c_] not in touches))), flush=True)
    lignes, t0 = [], time.time()
    for k, r in enumerate(paires.itertuples()):
        c = int(r.cik)
        prompt = ("Industries (Fama-French 49):\n%s\n\nCompany: %s. Its overall industry: %s.\n"
                  "One of its business segments is named: \"%s\".\n"
                  "First, in 'activite', say in at most 6 words what this segment does. Then, in 'secteur', copy the ONE "
                  "industry of the list above that best fits that activity. If the name does not tell, use the "
                  "company's overall industry." % (liste, noms[c], etiq.get(sect[c], "unclassifiable"),
                                                    decouper(r.membre)))
        if GEO.search(decouper(r.membre)) or GENERIQUE.match(decouper(r.membre)):
            lignes.append({"cik": c, "membre": r.membre, "ff49": sect[c], "ff49_societe": sect[c], "repondu": False,
                           "geographique": True})
            continue
        # v5 (29/11) : seuls les segments dont le classement v4 (ou le secteur de la société) touche une précision
        # corrigée sont relus ; les autres gardent leur réponse v4 (même prompt pour eux, à la précision près)
        cle_v4 = (c, r.membre)
        if cle_v4 in v4 and v4[cle_v4][0] not in touches and sect[c] not in touches:
            ff, act = v4[cle_v4]
            lignes.append({"cik": c, "membre": r.membre, "ff49": ff, "ff49_societe": sect[c], "repondu": True,
                           "geographique": False, "activite": act})
            continue
        rep = fino1.demander("segments", VERSION, (c, r.membre), prompt, schema, num_ctx=2048, max_tokens=100) or {}
        lignes.append({"cik": c, "membre": r.membre, "ff49": num_etiq.get(rep.get("secteur"), sect[c]),
                       "ff49_societe": sect[c], "repondu": bool(rep), "geographique": False,
                       "activite": rep.get("activite")})
        if (k + 1) % 200 == 0 and not filtre:
            pd.DataFrame(lignes).to_parquet(chemin("donnees", "derive", "fino1_segments.parquet"), index=False)
            print("  %d / %d (%.1f s par segment)" % (k + 1, len(paires), (time.time() - t0) / (k + 1)), flush=True)
    d = pd.DataFrame(lignes)
    if filtre:
        return d
    d.to_parquet(chemin("donnees", "derive", "fino1_segments.parquet"), index=False)
    print("total : %d ; répondus %.0f %% ; secteur différent de celui de la société %.0f %%" % (
        len(d), 100 * d["repondu"].mean(), 100 * (d["ff49"] != d["ff49_societe"]).mean()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
