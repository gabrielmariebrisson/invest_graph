"""Règles communes aux effectifs (scripts/effectifs_10k.py à l'extraction, ig/donnees/en_main.effectifs au chargement).

Sous-total pris pour le total (audit d'échantillon du 29/11/2026, vérifié dans les 10-K) :
- syndiqués : Safeway « agreements which covered approximately 36,000 employees », NOV « 24 employees represented by
  unions », PSEG « 7,900 employees represented by unions » ;
- un site : Regeneron « 550 people at our Rensselaer facility » ;
- un pays, QUAND IL QUALIFIE LE NOMBRE : Coca-Cola « 7,800 employees located in the United States », JPMorgan
  « 16,000 employees in the U.K. ».
Mais « 132,000 employees, about 93% of whom are located in the United States » (Lockheed) est un TOTAL : la zone ne
disqualifie que si elle suit immédiatement le mot « employees » (régression du 29/11 : la règle cherchait « located in »
dans les 40 caractères suivants et rejetait ce total, ≈ 1 000 sociétés-années perdues).
"""
import re

# marqueurs cherchés autour du nombre (50 caractères avant, 40 après)
AUTOUR = re.compile(r"\bcover(?:s|ed|ing)\b|represented by|\bunions?\b|collective(?:ly)? bargain|\bat our \w+|"
                    r"were ratified", re.I)
# zone qui QUALIFIE le nombre : juste après le nom (« employees located in the U.S. », « employees in the U.K. »)
ZONE_SUITE = re.compile(r"^[\s,]{0,2}(?:(?:who|that)\s+(?:are|were)\s+|(?:are|were)\s+)?(?:located|based|employed|working)?"
                        r"\s*(?:in|within|outside(?:\s+of)?)\s+(?:the\s+)?(?:Unit(?:ed)?(?:\s+States)?|U\.?\s?S\.?\b|U\.?\s?K\.?\b|"
                        r"North\s+America|Canada|Europe|Asia|India|China|Mexico|Germany|France|Japan|domestic)", re.I)
NOMS = re.compile(r"(?:employees|associates|team members|colleagues|people|persons|FTEs|full[- ]time equivalents)", re.I)


def sous_total(texte, debut, fin_nom):
    """texte[debut:…] commence au nombre ; fin_nom = fin du mot « employees » (ou équivalent)."""
    if AUTOUR.search(texte[max(0, debut - 50):fin_nom + 40]):
        return True
    return bool(ZONE_SUITE.match(texte[fin_nom:fin_nom + 60]))


def sous_total_phrase(phrase, valeur):
    """Même règle sur une phrase déjà extraite (60 caractères avant le nombre, 20 après le nom)."""
    ph = str(phrase)
    for forme in ("{:,}".format(int(valeur)), str(int(valeur)), "%.1f million" % (valeur / 1e6),
                  "%g thousand" % (valeur / 1e3)):
        k = ph.find(forme)
        if k >= 0:
            m = NOMS.search(ph, k + len(forme))
            fin = m.end() if m and m.start() - (k + len(forme)) < 60 else k + len(forme)
            return sous_total(ph, k, fin)
    return bool(AUTOUR.search(ph))


# nombre de salariés qui n'est PAS l'effectif total : plan social, salariés « affectés », « éligibles », participants à un
# programme, retraite, pension, diplômes (Kroger 2017-2026 : « 1,300 associates irrevocably accepted » une offre de
# retraite, « pensions for over 30,000 associates », « 3,000 associates … degrees » ; E22, 08/12/2026). Cherché dans la
# seule proposition du nombre (« EMPLOYEES Sara Lee has 145,900 employees » après « …reduce its use… » reste valide ;
# « 20,500 employees; a reduction of … » aussi)
HORS_SUJET = re.compile(r"reduc\w* (?:in|of|our|its|the)|reduction in force|workforce reduction|eliminat|layoff|severance|"
                        r"affecting|impacted|eligible|participat|irrevocabl|retirement offering|retiree|pension|degrees?\b|"
                        r"certificat|inactive employees|terminated", re.I)


def hors_sujet_phrase(phrase, valeur):
    """True si la proposition qui contient `valeur` parle d'un groupe de salariés qui n'est pas l'effectif total."""
    ph = re.sub(r"\s+", " ", str(phrase or ""))
    try:
        v = int(valeur)
    except (TypeError, ValueError):
        return False
    m = re.search(r"(?<![\d,.])" + re.escape("{:,}".format(v)) + r"(?![\d,])", ph) or \
        re.search(r"(?<![\d,.])" + str(v) + r"(?![\d,])", ph)
    if not m:
        return False
    avant = re.split(r"[.;]\s+|\n", ph[:m.start()])[-1]
    apres = re.split(r"[.;,]\s|\n", ph[m.end():])[0]     # « 16,800 employees, a reduction of … » reste valide
    return bool(HORS_SUJET.search(avant + " " + apres))
