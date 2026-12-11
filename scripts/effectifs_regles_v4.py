"""Règles d'effectifs v4 (plan/10 E22, 08/12/2026) : scripts/effectifs_10k.extraire + P1..P12.

Diagnostic sur les 951 sociétés-années sans effectif (2010-2022) : 585 textes présents où les règles v3 ne trouvaient
rien ; prototype testé sur ces 585 textes (195 récupérés, relus en phrase) et en non-régression sur 1 007 dépôts
(aucun total juste perdu ; 23 valeurs fausses corrigées : « fewer than 100 employees », « workforce was 85% White »…).
P1 temps plein + temps partiel ; P2 « full- and part-time » ; P3 « staff members », « individuals » après employ ;
P4 ancres have/has/our (+ garde : sujet = la société) ; P5 sous-total limité à la phrase, « N% of whom » neutralisé ;
P6 « number of employees … was N », refus de « N% » ; P7 autre date (« compared to… when we employed ») ;
P8 lieu à majuscule / domestically ; P9 fewer/less than, up to, represents ; P10 États-Unis + étranger ;
P11 liste par année → premier ; P12 « including N at our … » n'est pas un sous-total.
"""
import re

import effectifs_10k as E
from ig.donnees.effectifs_regles import AUTOUR, ZONE_SUITE

NB, NB2, _nombre = E.NB, E.NB2, E._nombre
# P2 : « full- and part-time », « full and part-time », « full-time and part-time »
QUAL = (r"(?:(?:full[- ]?(?:time)?\s*(?:and|or|&)\s*part[- ]time|full[- ]?time,?|part[- ]time,?|and\s+temporary|regular|"
        r"permanent|active|total|global|worldwide)\s+)*(?:equivalent\s+)?")
# P3 : « staff members », « individuals » (ce dernier, comme people, seulement après « employ »)
NOMS = r"(employees|associates|team members|colleagues|staff members|FTEs|full[- ]time equivalents|people|persons|individuals)"
# P4 : ancres « have / has / our / with » en plus
ANCRE = (r"(approximately|about|had|have|has|our|employ\w*|total of|workforce of|a total|consisted of|comprised? of|"
         r"over|more than|nearly|headcount of|totaled|totaling|of)")
R = re.compile(ANCRE + r"[^.\d]{0,40}?(?<![\d,.$])" + NB + NB2 + r"\s+" + QUAL + NOMS, re.I)
# P6 : « The number of employees, excluding temporary employees, at December 31, 2010 was 24,638 »
W = re.compile(r"(?:workforce|employees|headcount)\s+(?:of|was|totaled|totaling|numbered)\s+(?:approximately\s+|about\s+)?"
               + NB + r"(?![\d.,]*\s*(?:%|percent))|number of (?:our\s+)?(?:full[- ]time\s+)?employees\b[^.]{0,80}?\s(?:was|were|totaled)\s+"
               r"(?:approximately\s+|about\s+)?" + NB + r"(?![\d.,]*\s*(?:%|percent))", re.I)
# P11 : liste d'années « approximately 5,900, 5,700 and 5,400 employees at December 31, 2012, 2011 and 2010 » → premier
LISTE = re.compile(r"(?:employ\w*|had|have|has)\s+(?:approximately\s+|about\s+)?(?<![\d,.$])(\d{1,3}(?:,\d{3})+|\d{2,7})"
                   r"(?:,\s*\d{1,3}(?:,\d{3})*)+,?\s+and\s+\d{1,3}(?:,\d{3})*\s+" + r"(?:total\s+|full[- ]time\s+)?" + NOMS, re.I)
# P10 : « 22,600 employees in the United States and approximately 8,600 employees outside of the United States » → somme
DOM_INT = re.compile(r"(?:employ\w*|had|have|has)\s+(?:approximately\s+|about\s+)?(?<![\d,.$])" + NB + r"\s+" + NOMS +
                     r"\s+in\s+(?:the\s+)?(?:United States|U\.S\.|North America)\s+and\s+(?:approximately\s+|about\s+)?" + NB +
                     r"\s+" + NOMS + r"\s+(?:outside\s+(?:of\s+)?(?:the\s+)?(?:United States|U\.S\.|North America)|internationally|"
                     r"in\s+(?:our\s+)?international\s+operations)", re.I)
# P1 : « 175,000 full-time and 91,000 part-time employees » → somme
SPLIT = re.compile(r"(?<!with )(?:employ\w*|had|have|has|total of)\s+(?:approximately\s+|about\s+)?(?<![\d,.$])" + NB + r"\s+full[- ]time(?:\s+\w+)?,?\s+and\s+(?:approximately\s+|about\s+)?" + NB +
                   r"\s+part[- ]time\s+" + NOMS, re.I)

FIN_PHRASE = re.compile(r"\.\s+(?=[A-Z0-9])|;\s|\n")
POURCENT = re.compile(r"(?:approximately\s+|about\s+)?\d+(?:\.\d+)?\s*(?:%|percent)\s+of\s+(?:whom|which|them|these)\b[^.;\n]*", re.I)


def sous_total2(texte, debut, fin_nom):
    """P5 : même règle, mais la fenêtre s'arrête à la fin de la phrase et une proposition en pourcentage
    (« approximately 24% of whom were covered ») n'est pas un sous-total du nombre."""
    av = texte[max(0, debut - 50):debut]
    # P7 : effectif d'une autre date (« compared to November 30, 2018, when we employed 11,626 individuals »)
    av80 = re.split(r"\.\s+(?=[A-Z])|\n", texte[max(0, debut - 80):debut])[-1]
    if re.search(r"compared (?:to|with)|when we (?:had|employed)", av80, re.I):
        return True
    ap = texte[debut:fin_nom + 40]
    m = FIN_PHRASE.search(ap, fin_nom - debut)
    ap = ap[:m.start()] if m else ap
    ap = POURCENT.sub(" ", ap)
    if re.search(r"(?:fewer|less) than\s+$|up to\s+$|\brepresents?\b", av, re.I):   # P9
        return True
    ap = re.sub(r",?\s+including\s+\d[\d,]*\s+at our \w+", " ", ap)     # P12 : « 203 employees, including 187 at our Bethesda »
    if AUTOUR.search(av + ap):
        return True
    suite = texte[fin_nom:fin_nom + 60]
    # P8 : zone élargie — tout lieu à majuscule (« employees in Peru ») et « domestically »
    return bool(ZONE_SUITE.match(suite) or ZONE2.match(suite))


ZONE2 = re.compile(r"^[\s,]{0,2}(?:(?:who|that)\s+(?:are|were)\s+|(?:are|were)\s+)?(?:located|based|employed|working)?\s*"
                   r"(?:(?:in|within|outside(?:\s+of)?)\s+(?:the\s+)?[A-Z][a-z]+(?!\s+countries)|domestically|"
                   r"at\s+(?!(?:January|February|March|April|May|June|July|August|September|October|November|December|"
                   r"fiscal|year|the end|that|such|this)\b)[A-Z][A-Za-z]+)")
# P4 garde : sujet de la phrase = la société elle-même (« SoCalGas had 8,196 employees » dans le 10-K de Sempra : filiale)
SUJET_OK = re.compile(r"\b(?:we|our|us|the company|company's|the corporation|the registrant)\b", re.I)
NOMS_ENT = {}


def sujet_ok(texte, debut, cik):
    k = max(texte.rfind(". ", max(0, debut - 300), debut), texte.rfind("\n", max(0, debut - 300), debut))
    deb = texte[(k + 1 if k >= 0 else max(0, debut - 300)):debut]
    deb = re.sub(r"(?i)^.*?\b(?:as of|at|on)\s+(?:\w+\s+\d{1,2},?\s+)?\d{4},?", "", deb)
    if SUJET_OK.search(deb):
        return True
    noms = NOMS_ENT.get(cik, "").split(" | ")
    deb = re.sub(r",\s*including[^,]*,(?:\s*\w+\.,)?", " ", deb)          # « NRG …, including NRG Yield, Inc., had »
    caps = [c.strip(".,'") for c in re.findall(r"\b[A-Z][A-Za-z&'.-]+", deb)
            if c.lower().strip(".,'") not in ("as", "at", "on", "in", "the", "approximately", "about", "employees")]
    if not caps:
        return True                      # pas de sujet nommé (« Approximately 2,400 … »)
    vocab = set(w.lower() for n in noms for w in re.findall(r"[A-Za-z]{2,}", n)) | {"inc", "corp", "corporation", "co",
                                                                                   "company", "and", "its", "ltd"}
    # tous les mots à majuscule du sujet appartiennent au nom de la société (« Sempra Mexico had » : filiale → refus)
    return all(c.lower().rstrip("'s") in vocab or c.lower() in vocab for c in caps)


def extraire2(texte, regles=("P1", "P2", "P3", "P4", "P5", "P6", "P10", "P11"), cik=None):
    if not texte:
        return None, None
    st = sous_total2 if "P5" in regles else E.sous_total
    rx_list = [(R if {"P2", "P3", "P4"} & set(regles) else E.R, 2), (W if "P6" in regles else E.W, None)]
    best = None
    def cand(v, m, deb, fin):
        nonlocal best
        if not 10 <= v <= 3_000_000: return
        if st(texte, deb, fin): return
        if cik is not None and st is sous_total2 and E.sous_total(texte, deb, fin) and not sujet_ok(texte, deb, cik): return
        if best is None or v > best[0]:
            best = (v, re.sub(r"\s+", " ", texte[max(0, m.start() - 60):m.end() + 20]))
    for rx, g in rx_list:
        for m in rx.finditer(texte):
            if g is None:
                g2 = 1 if m.group(1) else 2
            else:
                g2 = g
            s = m.group(g2)
            if re.fullmatch(r"(19|20)\d\d", s.strip()): continue
            if rx is not W and rx is not E.W:
                nom = m.group(m.lastindex).lower()
                anc = m.group(1).lower()
                if nom in ("people", "persons", "individuals") and not anc.startswith("employ"): continue
                # restrictions par règle désactivée
                if "P3" not in regles and nom in ("staff members", "individuals"): continue
                if "P4" not in regles and anc in ("have", "has", "our"): continue
            cand(_nombre(s), m, m.start(g2), m.end())
    if "P1" in regles:
        for m in SPLIT.finditer(texte):
            a, b = m.group(1), m.group(2)
            if re.fullmatch(r"(19|20)\d\d", a.strip()) or re.fullmatch(r"(19|20)\d\d", b.strip()): continue
            cand(_nombre(a) + _nombre(b), m, m.start(1), m.end())
    if "P10" in regles:
        for m in DOM_INT.finditer(texte):
            cand(_nombre(m.group(1)) + _nombre(m.group(3)), m, m.start(1), m.end())
    if "P11" in regles:
        for m in LISTE.finditer(texte):
            if not re.fullmatch(r"(19|20)\d\d", m.group(1)):
                cand(_nombre(m.group(1)), m, m.start(1), m.end())
    return best if best else (None, None)
