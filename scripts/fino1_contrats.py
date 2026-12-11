"""Fino1 lit les contrats importants entre membres (8-K item 1.01, contrepartie non bancaire hors fusion) : montant,
durée, nature, part non annulable (BASES_MANQUANTES §2.6 et §4 ; plan/09 §4 arête « contrat »).

Entrée : contreparties_8k.parquet (1 353 dépôts, scripts/extraire_contreparties_8k.py) ; texte : section 1.01 du 8-K.
Chaque valeur doit être appuyée par une citation exacte du texte (DEC-48, `ig.donnees.fino1.verifier`) ; un montant
doit en plus apparaître dans sa citation (« $X million / billion »). Sinon : valeur manquante.
Datation : acceptation du 8-K (inchangée). Sortie : donnees/derive/fino1_contrats.parquet
(cik, cik_cible, acc, acceptation, nature, montant_usd, duree_annees, non_annulable, citations vérifiées).
Usage : python scripts/fino1_contrats.py [limite]
"""
import gzip
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from ig.donnees import fino1  # noqa: E402
from extraire_contreparties_8k import sections  # noqa: E402

VERSION = "contrats-v3"
NATURES = ["approvisionnement", "vente", "licence", "coentreprise", "service", "credit", "reglement_litige", "autre"]
SCHEMA = {"type": "object", "properties": {
    "nature": {"type": "string", "enum": NATURES},
    "montant_usd": {"type": ["number", "null"]}, "citation_montant": {"type": ["string", "null"]},
    "duree_annees": {"type": ["number", "null"]}, "citation_duree": {"type": ["string", "null"]},
    "non_annulable": {"type": ["boolean", "null"]}, "citation_non_annulable": {"type": ["string", "null"]},
    "partie": {"type": "boolean"}, "citation_partie": {"type": ["string", "null"]},
    "acheteur": {"type": "string", "enum": ["registrant", "counterparty", "none"]}},
    "required": ["partie", "citation_partie", "acheteur", "nature", "montant_usd", "citation_montant", "duree_annees", "citation_duree", "non_annulable",
                 "citation_non_annulable"]}
SYSTEME = ("You extract facts from SEC filings. Answer only from the text given. Every value must be supported by a "
           "citation copied EXACTLY from the text (a short contiguous passage). If the text does not state a value, "
           "answer null. Never estimate.")
PROMPT = """Read this 8-K Item 1.01 text and fill the JSON.
TEXT:
\"\"\"{texte}\"\"\"
Counterparty: {nom}

Rules:
- partie: true ONLY if {nom} (or one of its subsidiaries) SIGNS this agreement with the registrant, as a party
  (seller, buyer, lender, licensor, partner, plaintiff...). false if {nom} is only mentioned (target of a financed
  acquisition, former employer of an executive, example, guarantor of nothing);
- citation_partie: exact words showing that {nom} is a party; they must contain the name {nom};
- acheteur: who pays for goods, services, assets or licences: "registrant", "counterparty", or "none" (credit, joint
  venture, settlement...);
- nature: one of {natures} (settlement of a lawsuit = reglement_litige);
- montant_usd: the largest US dollar amount the text attaches to this agreement (payment, contract value, commitment,
  purchase obligation, credit amount). Convert "$12 million" to 12000000. null only if the text gives no dollar amount
  for the agreement;
- citation_montant: the exact words containing that amount, e.g. "pay $12 million to";
- duree_annees: the term of the agreement in years if stated ("a term of three years" -> 3), with its exact citation;
- non_annulable: true if take-or-pay / non-cancellable / firm minimum purchase commitment; false if terminable at will
  or for convenience; else null. Its citation must contain those words."""
# la citation « non annulable » doit porter sur l'annulation (Fino1 cite parfois une phrase sans rapport)
ANNULATION = re.compile(r"cancel|terminat|take[- ]or[- ]pay|minimum (?:purchase|volume|commitment)|firm commitment|"
                        r"irrevocab", re.I)
MONTANT = re.compile(r"\$\s?([\d.,]+)\s*(billion|million|thousand)?", re.I)
MULT = {"billion": 1e9, "million": 1e6, "thousand": 1e3, None: 1.0}


def montant_dans(citation, v):
    for m in MONTANT.finditer(citation or ""):
        try:
            x = float(m.group(1).replace(",", "")) * MULT[(m.group(2) or "").lower() or None]
        except ValueError:
            continue
        if v and abs(x - v) <= 0.01 * abs(v):
            return True
    return False


def meme_societe(c):
    """D3 (29/11) : la société et sa filiale ou son prédécesseur (Kraft Heinz → Kraft Heinz Foods, Zimmer Biomet →
    Biomet, DXC → CSC) ne sont pas deux contreparties. Prédécesseurs déclarés, ou tous les mots significatifs du nom
    de la cible présents dans le nom de la source (ou l'inverse)."""
    import zipfile
    import orjson
    pr = pd.read_csv(chemin("donnees", "brut", "sp500", "predecesseurs.csv"), comment="#")
    paires = {(int(a), int(b)) for a, b in zip(pr["cik_nouveau"], pr["cik_ancien"])}
    paires |= {(b, a) for a, b in paires}
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    vide = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "PLC", "LLC", "LP", "HOLDINGS", "HOLDING", "GROUP",
            "THE", "DE", "NEW", "OF", "AND", "INTERNATIONAL", "NV", "SA", "AG", "INCORPORATED"}
    mots = {}

    def m(k):
        if k not in mots:
            try:
                n = orjson.loads(z.read("CIK%010d.json" % int(k)))["name"]
            except KeyError:
                n = ""
            mots[k] = [w for w in re.findall(r"[A-Z0-9]+", n.upper()) if w not in vide and len(w) > 1]
        return mots[k]
    out = []
    for a, b in zip(c["cik"].astype(int), c["cik_cible"].astype(int)):
        ma, mb = m(a), m(b)
        # pas de règle « même premier mot » : General Electric / General Motors, American Express / American Airlines
        out.append(bool((a, b) in paires or (ma and mb and (set(mb) <= set(ma) or set(ma) <= set(mb)))))
    return pd.Series(out, index=c.index, dtype=bool)


def texte_section(cik, acc):
    f = chemin("donnees", "brut", "sec_8k", str(cik), acc + ".txt.gz")
    if not os.path.exists(f):
        return None
    t = gzip.open(f, "rt", errors="ignore").read()
    s = [x for it, x in sections(t, {"1.01"})]
    if not s:
        return None
    s = re.sub(r"<[^>]+>", " ", max(s, key=len))
    return re.sub(r"\s+", " ", s)[:7000]


def main(limite=None):
    if not fino1.disponible():
        sys.exit("Fino1 indisponible : lancer `ollama serve` et `ollama pull %s`" % fino1.MODELE)
    c = pd.read_parquet(chemin("donnees", "derive", "contreparties_8k.parquet"))
    c = c[(c["item"] == "1.01") & ~c["banque"] & ~c["operation"]].drop_duplicates(["cik", "cik_cible", "acc"])
    from ig.donnees.en_main import auto_mention
    c = c[~meme_societe(c) & ~auto_mention(c)]  # D3 bis (30/11) : propre nom du déclarant, actuel ou ancien
    if limite:
        c = c.head(int(limite))
    print("contrats à lire : %d" % len(c), flush=True)
    lignes, t0 = [], time.time()
    for k, r in enumerate(c.itertuples()):
        tx = texte_section(int(r.cik), r.acc)
        if not tx:
            continue
        rep = fino1.demander("contrats", VERSION, (r.acc, int(r.cik_cible)),
                             PROMPT.format(texte=tx, nom=r.nom.title(), natures=", ".join(NATURES)), SCHEMA,
                             systeme=SYSTEME) or {}
        lig = {"cik": int(r.cik), "cik_cible": int(r.cik_cible), "acc": r.acc, "acceptation": r.acceptation,
               "nature": rep.get("nature"), "montant_usd": np.nan, "duree_annees": np.nan, "non_annulable": np.nan,
               "repondu": bool(rep), "partie": False, "citation_partie": None, "acheteur": rep.get("acheteur")}
        # DEC-48 + D3 (29/11) : la cible doit être PARTIE au contrat, citation vérifiée contenant son nom
        cp = rep.get("citation_partie")
        premier = [w for w in re.findall(r"[A-Za-z0-9]+", r.nom.upper()) if len(w) > 2][:1]
        if rep.get("partie") is True and fino1.verifier(cp, tx) and premier and premier[0].lower() in (cp or "").lower():
            lig["partie"], lig["citation_partie"] = True, cp
        m = rep.get("montant_usd")
        if m and fino1.verifier(rep.get("citation_montant"), tx) and montant_dans(rep.get("citation_montant"), m):
            lig["montant_usd"], lig["citation_montant"] = float(m), rep["citation_montant"]
        d = rep.get("duree_annees")
        if d and 0 < d <= 50 and fino1.verifier(rep.get("citation_duree"), tx):
            lig["duree_annees"], lig["citation_duree"] = float(d), rep["citation_duree"]
        na = rep.get("non_annulable")
        if na is not None and fino1.verifier(rep.get("citation_non_annulable"), tx) and \
                ANNULATION.search(rep.get("citation_non_annulable") or ""):
            lig["non_annulable"], lig["citation_non_annulable"] = float(na), rep["citation_non_annulable"]
        lignes.append(lig)
        if (k + 1) % 25 == 0:
            pd.DataFrame(lignes).to_parquet(chemin("donnees", "derive", "fino1_contrats.parquet"), index=False)
            print("  %d / %d (%.1f s par contrat)" % (k + 1, len(c), (time.time() - t0) / (k + 1)), flush=True)
    d = pd.DataFrame(lignes)
    d.to_parquet(chemin("donnees", "derive", "fino1_contrats.parquet"), index=False)
    print("total : %d ; répondus %.0f %% ; montant vérifié %.0f %% ; durée %.0f %% ; non annulable %.0f %%" % (
        len(d), 100 * d["repondu"].mean(), 100 * d["montant_usd"].notna().mean(),
        100 * d["duree_annees"].notna().mean(), 100 * d["non_annulable"].notna().mean()))
    print(d["nature"].value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
