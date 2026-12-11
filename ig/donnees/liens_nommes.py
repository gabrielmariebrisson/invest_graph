"""Liens NOMMÉS entre entreprises tirés des Notes SEC (donnees/derive/notes_liens.parquet) → arêtes datées.

Types (plan/09 §4) :
  client       : fournisseur (déposant) → client nommé (axe MajorCustomers) ; poids = part des ventes si publiée
  banque       : déposant → banque nommée (LineOfCreditFacility) ; poids = capacité de crédit / actifs si publiée
  contrepartie : déposant → contrepartie nommée (CounterpartyName, LongTermContractsOrProgramsByCustomer)
  partie_liee  : déposant → partie liée nommée (RelatedPartyTransactionsByRelatedParty)
  participation: déposant → société dont il détient une participation (EquityMethodInvesteeName)
Un lien n'est visible qu'à partir de l'acceptation du dépôt. Rapprochement des noms : noms SEC actuels ET anciens
de chaque CIK du panneau, plus des alias bancaires (filiales : JPMorgan Chase Bank NA → JPMorgan Chase & Co).
"""
import re
import zipfile

import numpy as np
import orjson
import pandas as pd

from ig import chemin

TYPES = {"MajorCustomers": "client", "LineOfCreditFacility": "banque", "CounterpartyName": "contrepartie",
         "LongTermContractsOrProgramsByCustomer": "contrepartie", "RelatedPartyTransactionsByRelatedParty": "partie_liee",
         "ScheduleOfEquityMethodInvestmentEquityMethodInvesteeName": "participation"}
# formes juridiques seulement : les mots distinctifs (INTERNATIONAL, GROUP…) restent, sinon « American International
# Group » devient « AMERICAN » et capte toutes les « American … »
MOTS = r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|PLC|LLC|LP|L P|NV|N V|SA|AG|SE|THE|" \
       r"HOLDINGS?|HLDGS|MEMBER|DEL|DE|NEW|NATIONAL ASSOCIATION|NA|N A|AND|&)\b"
# un préfixe d'un seul de ces mots ne suffit pas (« Southern Glazer's » ≠ Southern Co, « Square 407 » ≠ Square)
GENERIQUES = {"AMERICAN", "SOUTHERN", "NORTHERN", "GENERAL", "UNITED", "FIRST", "NATIONAL", "PACIFIC", "ATLANTIC",
              "CENTRAL", "WESTERN", "EASTERN", "GLOBAL", "INTERNATIONAL", "CAPITAL", "SQUARE", "DISCOVERY", "ENERGY",
              "TRUST", "BANK", "STANDARD", "CONTINENTAL", "PUBLIC", "CONSOLIDATED", "UNIVERSAL", "DOMINION", "PROGRESS",
              "CROWN", "MARATHON", "ALLIED", "SERVICE", "SERVICES", "PIONEER", "LIBERTY", "SUMMIT", "ALLIANCE", "APEX",
              "PREMIER", "EMPIRE", "UNION", "FEDERAL", "STATE", "MIDWEST", "COASTAL", "ROYAL", "IMPERIAL", "GOLDEN",
              "EAGLE", "PHOENIX", "ATLAS", "TITAN", "VISTA", "NORTH", "SOUTH", "EAST", "WEST", "NEW YORK", "TEXAS",
              "CALIFORNIA", "FLORIDA", "MOTOROLA", "XEROX"}
# filiales bancaires et noms courants → nom de la maison mère cotée (vérifiés par la connaissance publique)
ALIAS = {
    "JPMORGAN CHASE BANK": "JPMORGAN CHASE", "JP MORGAN CHASE BANK": "JPMORGAN CHASE", "JPMORGAN": "JPMORGAN CHASE",
    "JP MORGAN": "JPMORGAN CHASE", "CHASE BANK": "JPMORGAN CHASE",
    "BANK OF AMERICA": "BANK OF AMERICA", "BOFA": "BANK OF AMERICA", "MERRILL LYNCH": "BANK OF AMERICA",
    "CITIBANK": "CITIGROUP", "CITI": "CITIGROUP", "CITIGROUP GLOBAL MARKETS": "CITIGROUP",
    "WELLS FARGO BANK": "WELLS FARGO", "WELLS FARGO SECURITIES": "WELLS FARGO",
    "US BANK": "US BANCORP", "U S BANK": "US BANCORP", "PNC BANK": "PNC FINANCIAL SERVICES",
    "GOLDMAN SACHS BANK USA": "GOLDMAN SACHS", "GOLDMAN SACHS LENDING PARTNERS": "GOLDMAN SACHS",
    "MORGAN STANLEY SENIOR FUNDING": "MORGAN STANLEY", "MORGAN STANLEY BANK": "MORGAN STANLEY",
    "SUNTRUST BANK": "SUNTRUST BANKS", "BRANCH BANKING TRUST": "BB T", "TRUIST BANK": "TRUIST FINANCIAL",
    "KEYBANK": "KEYCORP", "KEY BANK": "KEYCORP", "FIFTH THIRD BANK": "FIFTH THIRD BANCORP",
    "REGIONS BANK": "REGIONS FINANCIAL", "CAPITAL ONE BANK": "CAPITAL ONE FINANCIAL", "HUNTINGTON NATIONAL BANK":
    "HUNTINGTON BANCSHARES", "CITIZENS BANK": "CITIZENS FINANCIAL", "COMERICA BANK": "COMERICA",
    "MANUFACTURERS TRADERS TRUST": "M T BANK", "ZIONS FIRST NATIONAL BANK": "ZIONS BANCORPORATION",
    "BANK OF NEW YORK MELLON": "BANK OF NEW YORK MELLON", "STATE STREET BANK": "STATE STREET",
    "NORTHERN TRUST": "NORTHERN TRUST", "SILICON VALLEY BANK": "SVB FINANCIAL", "FIRST REPUBLIC BANK": "FIRST REPUBLIC",
    "U S GOVERNMENT": "", "US GOVERNMENT": "",
    "WALMART": "WALMART", "WAL MART": "WALMART", "WALMART STORES": "WALMART",
    "HOME DEPOT": "HOME DEPOT", "AMAZON": "AMAZON COM", "AMAZONCOM": "AMAZON COM", "APPLE": "APPLE",
    "MCKESSON": "MCKESSON", "CARDINAL HEALTH": "CARDINAL HEALTH", "AMERISOURCEBERGEN": "CENCORA",
    "COSTCO": "COSTCO WHOLESALE", "TARGET": "TARGET", "LOWES": "LOWES", "BEST BUY": "BEST BUY",
    "CVS": "CVS HEALTH", "CVS CAREMARK": "CVS HEALTH", "WALGREENS": "WALGREENS BOOTS ALLIANCE",
    "WALGREEN": "WALGREENS BOOTS ALLIANCE", "BOEING": "BOEING", "GENERAL MOTORS": "GENERAL MOTORS",
    "FORD": "FORD MOTOR", "FORD MOTOR": "FORD MOTOR", "MICROSOFT": "MICROSOFT", "ALPHABET": "ALPHABET",
    "GOOGLE": "ALPHABET", "FACEBOOK": "META PLATFORMS", "META": "META PLATFORMS", "VERIZON": "VERIZON COMMUNICATIONS",
    "AT T": "AT T", "ATT": "AT T", "COMCAST": "COMCAST", "DISH NETWORK": "DISH NETWORK", "KROGER": "KROGER",
}


# mots qui peuvent suivre le nom d'une société sans en désigner une autre (« Walmart Inc And Subsidiaries ») ; un
# autre mot distingue une société différente (« Coca-Cola Consolidated », « Coca-Cola European Partners » ≠ Coca-Cola)
NEUTRES = {"AND", "ITS", "SUBSIDIARIES", "SUBSIDIARY", "AFFILIATES", "AFFILIATED", "ENTITIES", "COMPANIES", "STORES",
           "USA", "US", "U", "S", "OPERATIONS", "WORLDWIDE"}
# dimensions qui restreignent la part à un segment, une région, un canal, un produit, une entité ou une fourchette :
# la part n'est alors pas celle du chiffre d'affaires total (General Mills → Walmart : 31 % d'un segment, 20 % au total)
PORTEE = re.compile(r"(BusinessSegments|StatementBusinessSegments|SegmentReportingInformation|ProductOrService|"
                    r"ProductsAndServices|Geographical|StatementGeographical|SalesChannel|LegalEntity|Subsegments|"
                    r"Range|ConsolidationItems)=")


def cle(nom):
    """Nom → clé comparable : CamelCase découpé, majuscules, mots juridiques retirés, sans espaces."""
    s = str(nom)
    s = re.sub(r"Member$", "", s)
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    s = re.sub(r"[^A-Za-z0-9 ]", " ", s).upper()
    s = re.sub(MOTS, " ", s)
    return " ".join(s.split())


def dictionnaire(ciks):
    """clé de nom → CIK, à partir des noms SEC actuels et anciens de chaque CIK du panneau (+ alias)."""
    z = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    noms = set(z.namelist())
    d, ambigus = {}, set()
    for c in ciks:
        f = "CIK%010d.json" % c
        if f not in noms:
            continue
        j = orjson.loads(z.read(f))
        for n in [j.get("name")] + [x.get("name") for x in j.get("formerNames", [])]:
            k = cle(n)
            if len(k.replace(" ", "")) < 4:
                continue
            if k in d and d[k] != c:
                ambigus.add(k)
            d[k] = c
    for k in ambigus:
        d.pop(k, None)
    for a, b in ALIAS.items():
        ka, kb = cle(a), cle(b)
        if b == "":
            d[ka] = None                          # nom générique (État américain) : jamais rapproché
        elif kb in d:
            d[ka] = d[kb]
    return d


def rapprocher(membre, d, sans_espace):
    k = cle(membre)
    if k in d:
        return d[k]
    ks = k.replace(" ", "")
    if ks in sans_espace:
        return sans_espace[ks]
    # préfixe : « Walmart Inc And Subsidiaries » → « WALMART » (au moins 5 lettres, mot entier)
    mots = k.split()
    for n in range(len(mots) - 1, 0, -1):
        p = " ".join(mots[:n])
        if p not in d or len(p.replace(" ", "")) < 5:
            continue
        if n == 1 and (p in GENERIQUES or len(p) < 6):
            continue
        if not set(mots[n:]) <= NEUTRES:
            continue
        return d[p]
    return None


def construire(ciks_panneau, cik_vers_tickers):
    n = pd.read_parquet(chemin("donnees", "derive", "notes_liens.parquet"))
    n = n[n["axe"].isin(TYPES)].copy()
    d = dictionnaire(ciks_panneau)
    sans_espace = {k.replace(" ", ""): v for k, v in d.items()}
    membres = n["membre"].drop_duplicates()
    corr = {m: rapprocher(m, d, sans_espace) for m in membres}
    n["cik_cible"] = n["membre"].map(corr)
    n["cik"] = n["cik"].astype(int)
    n = n[n["cik_cible"].notna()]
    n["cik_cible"] = n["cik_cible"].astype(int)
    n = n[n["cik_cible"] != n["cik"]]                       # pas de lien vers soi-même
    n["type"] = n["axe"].map(TYPES)
    n["accepted"] = pd.to_datetime(n["accepted"], errors="coerce")
    # liens clients : seulement des faits sur le chiffre d'affaires TOTAL (pas un segment, pas les créances ni les
    # dérivés : Southern Co → Morgan Stanley, Berkshire → Walmart via McLane)
    cl = n["type"] == "client"
    portee = n["segments"].astype(str).str.contains(PORTEE)
    bench = n["segments"].astype(str).str.extract(r"ConcentrationRiskByBenchmark=([^;]+)")[0].fillna("")
    sur_ventes = (bench.eq("") | bench.str.contains("Revenue|Sales", case=False)) & \
        n["tag"].str.contains("Revenue|Sales|ConcentrationRisk|MajorCustomer", case=False)
    n = n[~cl | (~portee & sur_ventes)]
    # période du dépôt seulement (audit d'échantillon du 29/11/2026) : un 10-K publie aussi, pour comparaison, les
    # parts des exercices passés ; un client sorti sous 10 % n'a plus de valeur pour l'exercice courant, et la part
    # d'il y a deux ans restait seule (Micron → Intel 14 % de 2016 dans le 10-K 2018 ; Applied Materials → Micron
    # 11 % de 2016 jusqu'à fin 2018) → période close moins de 200 jours avant le dépôt (10-K : ≤ 90 jours après la
    # clôture) ; la date la plus récente des faits du dépôt ne suffit pas : le seul fait Intel du 10-K 2018 est de 2016
    dd_ = pd.to_datetime(n["ddate"].astype(str), format="%Y%m%d", errors="coerce")
    n = n[(pd.to_datetime(n["accepted"]) - dd_) <= pd.Timedelta(days=200)]
    # poids : part des ventes (client) quand elle est publiée, sinon 1 (le lien existe)
    pct = n["tag"].isin(["ConcentrationRiskPercentage1", "ConcentrationRiskPercentage",
                         "EntityWideRevenueMajorCustomerPercentage", "RevenueOfMajorCustomersPercentage"]) & \
        n["uom"].eq("pure") & n["value"].between(0, 1)
    n["part"] = np.where(pct, n["value"], np.nan)
    agg = (n.groupby(["type", "cik", "cik_cible", "adsh", "accepted", "form"])
           .agg(part=("part", "max"), faits=("tag", "size"), membre=("membre", "first"))
           .reset_index())
    # corrections manuelles documentées (donnees/brut/sp500/corrections_clients.csv)
    import os
    cc_p = chemin("donnees", "brut", "sp500", "corrections_clients.csv")
    if os.path.exists(cc_p):
        for r in pd.read_csv(cc_p, comment="#").itertuples():
            m_ = (agg["type"] == "client") & (agg["cik"] == int(r.cik)) & (agg["membre"] == r.membre)
            if pd.notna(r.part_min):
                m_ &= agg["part"] > float(r.part_min)
            agg = agg[~m_]
    agg["ticker_source"] = agg["cik"].map(cik_vers_tickers)
    agg["ticker_cible"] = agg["cik_cible"].map(cik_vers_tickers)
    return agg, corr
