"""Attributs ajoutés au panneau le 13/11/2026 pour couvrir le plan (plan/09 §3.2, §4, §6 ; cartographie §3–§5).

Chaque fonction ne lit que des données publiées AVANT la date de décision et renvoie des valeurs brutes
[M, N] (ou [M] pour le contexte) ; le panneau les convertit en rangs du mois et ajoute un drapeau de présence.

  evenements_8k    T-15 / T-16 couche 1 : 8-K par famille d'items, importance divisée par 2 chaque mois (plan §4)
  finra            T-02 : positions vendues à découvert (2017-12+), jours de couverture, part du volume à découvert
  innovation       T-10 : brevets délivrés sur 12 mois (nombre, valeur KPSS en $)
  notes            T-08 / T-10 : concentration des clients, part des ventes à l'État, part du CA hors États-Unis
  expositions      T-08 / T-04 : bêtas sur 60 mois (≥ 24) aux facteurs économiques, au secteur et aux thèmes
  contexte         nœuds facteurs économiques : crédit, pétrole, dollar, cuivre, yuan
"""
import glob
import os
import re
import zipfile

import numpy as np
import pandas as pd

from ig import chemin

# ---------------------------------------------------------------- 8-K
FAMILLES_8K = {
    "evt_resultats": {"2.02", "12"}, "evt_contrat": {"1.01"}, "evt_fin_contrat": {"1.02"},
    "evt_acquisition_cession": {"2.01", "2"}, "evt_dette": {"2.03", "2.04"},
    "evt_depreciation_restructuration": {"2.05", "2.06"}, "evt_dirigeants": {"5.02"},
    "evt_retraitement_auditeur": {"4.01", "4.02", "4"}, "evt_alerte": {"3.01", "1.03", "3"},
    "evt_communication": {"7.01", "8.01", "5"},
}


def evenements_8k(cik_ent, dates_dec, M, N, horizon_jours=365):
    """Somme des 8-K de chaque famille, chacun pesant 0,5^(âge en mois) ; visibles après leur acceptation."""
    h = pd.read_parquet(chemin("donnees", "derive", "huit_k_index.parquet"))
    acc = pd.to_datetime(h["acceptation"], errors="coerce", utc=True).dt.tz_localize(None)
    acc = acc.fillna(pd.to_datetime(h["date"]))
    dd = pd.DatetimeIndex(dates_dec).values
    out = {k: np.zeros((M, N), np.float32) for k in list(FAMILLES_8K) + ["evt_total"]}
    jours_res = np.full((M, N), np.nan)
    for cik, t, items in zip(h["cik"].astype(int), acc.values, h["items"].fillna("").astype(str)):
        ents = cik_ent.get(cik)
        if not ents:
            continue
        a0 = int(np.searchsorted(dd, t, side="right"))          # première décision strictement après l'acceptation
        fam = [k for k, s in FAMILLES_8K.items() if s & {x.strip() for x in items.split(",")}]
        for a in range(a0, M):
            age = (dd[a] - t) / np.timedelta64(1, "D")
            if age > horizon_jours:
                break
            w = 0.5 ** (age / 30.44)
            for i in ents:
                out["evt_total"][a, i] += w
                for k in fam:
                    out[k][a, i] += w
                if "evt_resultats" in fam:
                    jours_res[a, i] = age if np.isnan(jours_res[a, i]) else min(jours_res[a, i], age)
    out["jours_depuis_resultats"] = jours_res
    return out


# ---------------------------------------------------------------- FINRA
def _symbole_finra(cle):
    s = cle[2:] if cle[:2] in ("T:", "F:", "K:") else cle
    s = re.sub(r"-\d{6}$", "", s)                      # suffixe de sortie des radiés (« AGN-201503 »)
    return s.replace("-", ".")


def finra(tick, dates_dec, M, N):
    """Positions à découvert brutes (actions) et jours de couverture : dernier relevé dont le règlement date d'au moins
    10 jours avant la décision (publication ≈ 7 jours ouvrés après) ; part du volume à découvert sur 21 séances."""
    dd = pd.DatetimeIndex(dates_dec)
    sym = {_symbole_finra(t): i for i, t in enumerate(tick)}
    alt = {k.replace(".", "/"): v for k, v in sym.items()} | {k.replace(".", ""): v for k, v in sym.items()}
    pos = np.full((M, N), np.nan)
    dtc = np.full((M, N), np.nan)
    rel = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "finra", "short_interest", "*.parquet"))):
        d = pd.read_parquet(f, columns=["symbolCode", "settlementDate", "currentShortPositionQuantity",
                                        "daysToCoverQuantity"])
        d["i"] = d["symbolCode"].map(lambda s: sym.get(s, alt.get(s)))
        rel.append(d.dropna(subset=["i"]))
    if rel:
        r = pd.concat(rel, ignore_index=True)
        r["dispo"] = pd.to_datetime(r["settlementDate"]) + pd.Timedelta(days=10)
        r = r.sort_values("dispo")
        for i, g in r.groupby("i"):
            k = np.searchsorted(g["dispo"].values, dd.values, side="left") - 1
            ok = k >= 0
            pos[ok, int(i)] = g["currentShortPositionQuantity"].values[k[ok]]
            dtc[ok, int(i)] = g["daysToCoverQuantity"].values[k[ok]]
        # au-delà de 45 jours sans relevé : inconnu
        for i, g in r.groupby("i"):
            k = np.searchsorted(g["dispo"].values, dd.values, side="left") - 1
            vieux = (k < 0) | ((dd.values - g["dispo"].values[np.maximum(k, 0)]) > np.timedelta64(45, "D"))
            pos[vieux, int(i)] = np.nan
            dtc[vieux, int(i)] = np.nan
    vol = np.full((M, N), np.nan)
    morceaux = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "finra", "short_volume", "*.parquet"))):
        d = pd.read_parquet(f, columns=["date", "symbole", "short", "total"])
        d["i"] = d["symbole"].map(lambda s: sym.get(s, alt.get(s)))
        d = d.dropna(subset=["i"])
        morceaux.append(d.groupby(["date", "i"])[["short", "total"]].sum().reset_index())
    if morceaux:
        v = pd.concat(morceaux, ignore_index=True)
        v["date"] = pd.to_datetime(v["date"])
        s_ = v.pivot_table(index="date", columns="i", values="short", aggfunc="sum").sort_index()
        t_ = v.pivot_table(index="date", columns="i", values="total", aggfunc="sum").reindex(s_.index)
        s21 = s_.rolling(21, min_periods=10).sum()
        t21 = t_.rolling(21, min_periods=10).sum()
        ratio = (s21 / t21)
        idx = ratio.index.values
        for a, d0 in enumerate(dd.values):
            k = np.searchsorted(idx, d0, side="left") - 1         # jusqu'à la veille de la décision
            if k < 0 or (d0 - idx[k]) > np.timedelta64(10, "D"):
                continue
            row = ratio.iloc[k]
            for i, x in row.dropna().items():
                vol[a, int(i)] = x
    return {"_vad_actions": pos, "jours_couverture_vad": dtc, "part_volume_vad": vol}


# ---------------------------------------------------------------- brevets
def innovation(ent_permno, dates_dec, M, N):
    """Brevets délivrés pendant les 12 mois avant la décision : nombre et valeur KPSS nominale (millions de $)."""
    z = zipfile.ZipFile(chemin("donnees", "brut", "kpss", "KPSS_2025.zip"))
    k = pd.read_csv(z.open(z.namelist()[0]), usecols=["permno", "issue_date", "xi_nominal"])
    k["issue_date"] = pd.to_datetime(k["issue_date"].astype(str), format="%Y%m%d", errors="coerce")   # AAAAMMJJ
    perm_ents = {}
    for i, p_ in ent_permno.items():
        perm_ents.setdefault(int(p_), []).append(i)
    k = k[k["permno"].isin(perm_ents.keys()) & (k["issue_date"] >= "1997-01-01")]
    dd = pd.DatetimeIndex(dates_dec)
    nb = np.zeros((M, N), np.float32)
    val = np.zeros((M, N), np.float32)
    for p_, g in k.groupby("permno"):
        t = g["issue_date"].values
        o = np.argsort(t)
        t, x = t[o], np.nan_to_num(g["xi_nominal"].values[o])
        cx = np.concatenate([[0.0], np.cumsum(x)])
        hi = np.searchsorted(t, dd.values, side="left")
        lo = np.searchsorted(t, (dd - pd.DateOffset(years=1)).values, side="left")
        for i in perm_ents[int(p_)]:
            nb[:, i] = hi - lo
            val[:, i] = cx[hi] - cx[lo]
    fin = pd.Timestamp(k["issue_date"].max()) if len(k) else None
    if fin is not None:                                        # après la fin des données KPSS : inconnu
        apres = dd > fin
        nb[apres] = np.nan
        val[apres] = np.nan
    return {"_brevets_nb": nb, "_brevets_valeur_musd": val}


# ---------------------------------------------------------------- Notes SEC
GOUV = re.compile(r"government|federal|departmentofdefense|dod\b|usgovernment|unitedstatesgovernment|military",
                  re.I)
US = {"US", "UnitedStates", "USA", "Domestic", "UnitedStatesOfAmerica", "U.S.", "NorthAmericaUnitedStates"}
# TOTAUX hors États-Unis seulement. « RestOfWorld » est un RÉSIDUEL (Edwards 2020 : RestOfWorld 436 M$ à côté de
# l'Europe 974 et du Japon 460) : il va avec les autres régions (section C, 08/12/2026)
HORS_US = {"NonUs", "International", "Foreign", "OutsideUnitedStates", "NonUS", "Foreigncountries",
           "ForeignCountries", "InternationalMember", "TotalInternational", "TotalForeign", "NonUnitedStates"}


# ---- concentration des clients et ventes à l'État : règles cas par cas (vérifiées sur Intel et Lockheed Martin)
TAGS_PCT = {"ConcentrationRiskPercentage1", "ConcentrationRiskPercentage", "EntityWideRevenueMajorCustomerPercentage",
            "RevenueOfMajorCustomersPercentage"}
TAGS_PCT_VENTES = {"EntityWideRevenueMajorCustomerPercentage", "RevenueOfMajorCustomersPercentage"}
TAGS_CA = {"Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "SalesRevenueServicesNet"}
AXES_CONC = {"ConcentrationRiskByBenchmark", "ConcentrationRiskByType", "MajorCustomers", "CounterpartyName", "Range"}
AXES_SEGMENT = {"BusinessSegments", "StatementBusinessSegments", "ConsolidationItems"}
# membres qui regroupent plusieurs clients (Intel publie ses 3 plus gros clients réunis à côté de chacun d'eux)
AGREGAT = re.compile(r"^others?|others$|top\s*\d|top(two|three|four|five|six|seven|eight|nine|ten)|"
                     r"(two|three|four|five|six|seven|eight|nine|ten|\d+)(largest|biggest|major|top)|"
                     r"largest(two|three|four|five|ten|\d+)|customers$|^total|^all|remaining|aggregate|combined|groupof|accountfor|percent|"
                     r"(providers|distributors|retailers|wholesalers|dealers|hospitals|pharmacies|sales|channels|"
                     r"partners)$", re.I)
# type de risque qui ne porte pas sur un client (produit, géographie, crédit, fournisseur) et bases de calcul partielles
TYPE_NON_CLIENT = re.compile(r"geograph|product|credit|supplier|receivable|vendor|purchas|international|domestic|"
                             r"foreign", re.I)
BASE_PARTIELLE = re.compile(r"^contractrevenue|collaborat|licens|royalt", re.I)
# ventes à l'État américain : la FMS (vente militaire à l'étranger PAR le gouvernement américain) en fait partie
ETRANGER = re.compile(r"foreign(?!militarysales)|nonus|non\s*u\.?s\.?gov|international|stateandlocal|statelocal|"
                      r"local|municipal|debt|sponsored|andother|commercial|academic|mortgage|certificate|obligation|bond|securit|loan|"
                      r"receivable|nongovernment", re.I)
PARTIE_ETAT = re.compile(r"excluding|nondepartment|department|dod|militarysales|intelligence|^other|agencies$", re.I)


def _dims(seg):
    d = {}
    for part in str(seg).strip(";").split(";"):
        if "=" in part:
            a, m = part.split("=", 1)
            d[a.split(":")[-1]] = m.split(":")[-1]
    return d


_FIN_DEPOT = {}


def _derniere_periode(df):
    """Dans un dépôt, ne garder que la période la plus récente DU DÉPÔT (un 10-K republie les années précédentes ;
    si l'année en cours n'a plus de ligne, la ligne de l'an dernier n'est pas reprise : Regeneron après le COVID)."""
    fin = df["adsh"].map(_FIN_DEPOT) if _FIN_DEPOT else df.groupby("adsh")["ddate"].transform("max")
    return df[df["ddate"].astype(str) == fin.astype(str)]


def fixer_fins_depots():
    """Date de clôture de chaque dépôt (champ « period » de sub.tsv, repris dans notes_liens)."""
    _FIN_DEPOT.clear()
    d = pd.read_parquet(chemin("donnees", "derive", "notes_liens.parquet"), columns=["adsh", "period"])
    d = d.drop_duplicates("adsh")
    _FIN_DEPOT.update(dict(zip(d["adsh"], d["period"].astype(str).str[:8])))


def concentration_par_depot(n):
    """Plus forte part des ventes réalisée avec UN client, par dépôt.

    Gardé : part publiée sur le chiffre d'affaires (pas les créances), au niveau de l'entreprise (une part
    mesurée dans un segment, une région, un canal ou un produit est écartée), pour un client individuel.
    Écarté : membres agrégés (TopTenCustomers, OtherCustomers, PharmaCustomers…), borne basse d'une fourchette.
    Une ligne sans client nommé n'est prise que si le dépôt ne nomme aucun client individuel (elle regroupe
    souvent plusieurs clients quand des clients nommés existent à côté, cas d'Intel)."""
    p = n[n["tag"].isin(TAGS_PCT) & n["value"].between(0, 1)].copy()
    p["d"] = p["segments"].map(_dims)
    bench = p["d"].map(lambda d: d.get("ConcentrationRiskByBenchmark", ""))
    typ = p["d"].map(lambda d: d.get("ConcentrationRiskByType", ""))
    client = p["d"].map(lambda d: d.get("MajorCustomers") or d.get("CounterpartyName") or "")
    ventes = np.where(bench != "", bench.str.contains("Revenue|Sales", case=False),
                      p["tag"].isin(TAGS_PCT_VENTES) | typ.str.fullmatch(r"CustomerConcentrationRisk(Member)?")
                      | (client != ""))
    entreprise = p["d"].map(lambda d: set(d) <= AXES_CONC and d.get("Range", "") != "Minimum")
    type_client = typ.str.contains("Customer", case=False) & ~typ.map(lambda t: bool(TYPE_NON_CLIENT.search(t)))
    base_ok = ~bench.map(lambda b: bool(BASE_PARTIELLE.search(b)))
    # sans client nommé, le type doit dire « client » ; avec un client nommé, il ne doit pas dire autre chose
    p = p[ventes & entreprise & base_ok & ((client == "") & type_client
                                          | (client != "") & ~typ.map(lambda t: bool(TYPE_NON_CLIENT.search(t))))]
    p["client"] = client.loc[p.index]
    p = _derniere_periode(p)
    p["individuel"] = (p["client"] != "") & ~p["client"].map(lambda c: bool(AGREGAT.search(c))).astype(bool)
    p["sans_nom"] = (p["client"] == "") & (p["value"] < 0.999)      # 100 % sans nom = ligne « total » d'un tableau
    a_nom = p.groupby("adsh")["individuel"].transform("any")
    garde = p[p["individuel"] | (p["sans_nom"] & ~a_nom)]
    return garde.groupby(["adsh", "cik", "accepted"])["value"].max().reset_index()[["cik", "accepted", "value"]]


def _total_etat(membres_valeurs):
    """{membre: valeur} des membres « État américain » d'une même portée → ventes totales à l'État, sans double compte.
    Total publié (USGovernment…) s'il existe ; sinon deux découpages possibles, chacun en parties disjointes :
    par client (DoD / renseignement / autres agences : Leidos) ou par canal (hors FMS / FMS : Lockheed) ; on additionne
    les parties de chaque découpage et on garde le plus grand (les deux découpages décrivent le même total)."""
    tot = [v for m, v in membres_valeurs.items() if not PARTIE_ETAT.search(m)]
    if tot:
        return max(tot), max(tot)
    lo = {m.lower().replace(".", ""): v for m, v in membres_valeurs.items()}
    canal = sum(v for m, v in lo.items() if "militarysales" in m)
    client = sum(v for m, v in lo.items() if "militarysales" not in m)
    # (somme des parties, plus grande partie) : l'appelant revient à la plus grande si la somme dépasse le total
    # (parties emboîtées : « ministères et agences » contient déjà « DoD » chez CSRA)
    return max(canal, client), max(lo.values())


def _choisir(somme_max, total):
    s_, m_ = somme_max
    return s_ if s_ <= 1.02 * total else m_


def ventes_etat_par_depot(n):
    """Part des ventes réalisée avec l'État américain, par dépôt : publiée en % (MajorCustomers = gouvernement) ou,
    à défaut, montant des ventes à l'État (Lockheed Martin, Raytheon…) / chiffre d'affaires annuel du même exercice."""
    mc = n[n["segments"].str.contains(r"(?:^|;|:)(?:MajorCustomers|CounterpartyName|ConcentrationRiskByType)=",
                                      na=False)].copy()
    mc = mc.drop_duplicates(["adsh", "tag", "ddate", "qtrs", "segments", "value"])
    mc["d"] = mc["segments"].map(_dims)
    # l'État peut être nommé comme client, comme contrepartie ou comme type de risque (L3Harris, Leidos)
    mc["m"] = mc["d"].map(lambda d: next((d[a] for a in ("MajorCustomers", "CounterpartyName", "ConcentrationRiskByType")
                                          if a in d and GOUV.search(d[a])), ""))
    mc = mc[(mc["m"] != "") & ~mc["m"].str.contains(ETRANGER, na=False)]
    # 1) pourcentages publiés, au niveau de l'entreprise
    # une « vente » de moins de 1 $ est une part mal balisée (Timken publie 0,07 sous Revenues en USD)
    mal_balise = mc["tag"].isin(TAGS_CA) & (mc["value"] > 0) & (mc["value"] <= 1)
    p = mc[(mc["tag"].isin(TAGS_PCT) | mal_balise) & mc["value"].between(0, 1)]
    p = p[p["d"].map(lambda d: set(d) <= AXES_CONC and d.get("Range", "") != "Minimum")]
    bench = p["d"].map(lambda d: d.get("ConcentrationRiskByBenchmark", ""))
    client_nomme = p["d"].map(lambda d: "MajorCustomers" in d and bool(GOUV.search(d["MajorCustomers"])))
    ventes = bench.str.contains("Revenue|Sales", case=False)
    # État identifié seulement par le type de risque ou la contrepartie : la mesure doit porter sur les ventes
    p = _derniere_periode(p[ventes | ((bench == "") & client_nomme)])
    pc = pd.DataFrame([(adsh, cik, acc, _choisir(_total_etat(dict(zip(g["m"], g["value"]))), 1.0))
                       for (adsh, cik, acc), g in p.groupby(["adsh", "cik", "accepted"])],
                      columns=["adsh", "cik", "accepted", "value"])
    # 2) montants annuels en $ : total entreprise, sinon somme des segments opérationnels
    a = mc[mc["tag"].isin(TAGS_CA) & (mc["uom"] == "USD") & (mc["qtrs"].astype(str) == "4") & ~mal_balise]
    a = a[a["d"].map(lambda d: "MajorCustomers" in d and set(d) <= {"MajorCustomers"} | AXES_SEGMENT
                     and d.get("ConsolidationItems", "OperatingSegments") == "OperatingSegments")]
    a = _derniere_periode(a)
    a["seg"] = a["d"].map(lambda d: d.get("BusinessSegments") or d.get("StatementBusinessSegments") or "")
    lignes = []
    for (adsh, cik, acc, dd), g in a.groupby(["adsh", "cik", "accepted", "ddate"]):
        g = g.drop_duplicates(["seg", "m"])
        h = g[g["seg"] == ""]
        if len(h):
            v = _total_etat(dict(zip(h["m"], h["value"])))
        else:
            parts = [_total_etat(dict(zip(s_["m"], s_["value"]))) for _, s_ in g.groupby("seg")]
            v = (sum(x[0] for x in parts), sum(x[1] for x in parts))
        lignes.append((adsh, int(cik), acc, pd.Timestamp(str(dd)), v[0], v[1]))
    am = pd.DataFrame(lignes, columns=["adsh", "cik", "accepted", "fin", "montant", "montant_max"])
    if len(am):
        f = pd.read_parquet(chemin("donnees", "derive", "sec_faits.parquet"))
        ca = f[f["cle"] == "rev_a"][["cik", "fin", "valeur"]].drop_duplicates(["cik", "fin"])
        ca["fin"] = pd.to_datetime(ca["fin"])
        am = am.merge(ca, on=["cik", "fin"], how="left")
        am["montant"] = np.where(am["montant"] <= 1.02 * am["valeur"], am["montant"], am["montant_max"])
        am["value"] = am["montant"] / am["valeur"]
        am = am[am["value"].between(0, 1.02)]
        am["value"] = am["value"].clip(upper=1)
        am = am[~am["adsh"].isin(set(pc["adsh"]))]              # le % publié prime
        pc = pd.concat([pc, am[["adsh", "cik", "accepted", "value"]]], ignore_index=True)
    pc["cik"] = pc["cik"].astype(int)
    return pc[["cik", "accepted", "value"]]


def _serie_par_entite(df, val, cik_ent, dates_dec, M, N, validite_mois=18):
    """df (cik, accepted, val) → [M, N] : dernière valeur acceptée avant la décision, au plus `validite_mois`."""
    # même règle que en_main._par_depot, qui réunit les dépôts de TOUS les CIK d'une entité (ancien CIK + holding) :
    # l'écriture CIK par CIK laissait le dernier écraser les autres, NaN compris (08/12/2026)
    from ig.donnees.en_main import _par_depot
    return _par_depot(df, val, cik_ent, dates_dec, M, N, validite=int(validite_mois * 30.44))


def notes(cik_ent, dates_dec, M, N):
    """Concentration des clients (plus forte part des ventes à un client), part des ventes à l'État, part du chiffre
    d'affaires hors des États-Unis, d'après les Notes SEC (2011+ pour le détail)."""
    out = {}
    n = pd.read_parquet(chemin("donnees", "derive", "notes_liens.parquet"),
                        columns=["adsh", "cik", "accepted", "tag", "uom", "value", "segments", "axe", "membre", "ddate",
                                 "qtrs"])
    n["accepted"] = pd.to_datetime(n["accepted"], errors="coerce")
    n["cik"] = n["cik"].astype(int)
    n = n.drop_duplicates(["adsh", "tag", "ddate", "qtrs", "segments", "value"])
    fixer_fins_depots()
    conc = concentration_par_depot(n)
    out["concentration_clients"] = _serie_par_entite(conc, "value", cik_ent, dates_dec, M, N, validite_mois=15)
    gv = ventes_etat_par_depot(n)
    out["part_ventes_etat"] = _serie_par_entite(gv, "value", cik_ent, dates_dec, M, N, validite_mois=15)
    gp = chemin("donnees", "derive", "notes_geo.parquet")
    if os.path.exists(gp):
        g = pd.read_parquet(gp)
        g["accepted"] = pd.to_datetime(g["accepted"], errors="coerce")
        g["cik"] = g["cik"].astype(int)
        g["m"] = g["membre"].str.replace("Member$", "", regex=True).str.split(":").str[-1]
        # zones qui englobent les États-Unis : jamais comptées dans le reste du monde
        englobantes = {"Americas", "NorthAmerica", "WesternHemisphere", "Worldwide", "World", "AmericasMember"}
        # « TotalNorthAmerica », « TotalAmericas »… englobent les États-Unis ; un « Total… » non listé dans HORS_US est un
        # sous-total qui ferait double compte avec ses régions (Newell 2014 : 0,66 au lieu de 0,28 ; 08/12/2026)
        g = g[~(g["m"].isin(englobantes) | (g["m"].str.startswith("Total") & ~g["m"].isin(HORS_US)))]
        g["zone"] = np.where(g["m"].isin(US), "us", np.where(g["m"].isin(HORS_US), "hors", "autre"))
        # un chiffre par (dépôt, zone, date) : la plus grande valeur parmi les balises de chiffre d'affaires
        # un chiffre par (dépôt, membre) : la plus grande valeur parmi les balises de chiffre d'affaires, dernière date
        from ig.donnees.en_main import courant
        g = courant(g)                                     # période du dépôt seulement (pas les comparaisons)
        h = g.sort_values("ddate").groupby(["adsh", "cik", "accepted", "zone", "m"])["value"].last().reset_index()
        t = h.pivot_table(index=["adsh", "cik", "accepted"], columns="zone", values="value", aggfunc="sum").reset_index()
        for z_ in ("us", "hors", "autre"):
            if z_ not in t:
                t[z_] = np.nan
        # « hors États-Unis » publié : hors / (US + hors) ; sinon les autres zones publiées forment le reste du monde
        reste = np.where(t["hors"].notna(), t["hors"], t["autre"])
        t["part_hors_usa"] = np.where(t["us"].notna() & np.isfinite(reste) & (t["us"] + reste > 0),
                                      reste / (t["us"] + reste), np.nan)
        t.loc[(t["part_hors_usa"] < 0) | (t["part_hors_usa"] > 1), "part_hors_usa"] = np.nan
        out["part_ca_hors_usa"] = _serie_par_entite(t[["cik", "accepted", "part_hors_usa"]], "part_hors_usa",
                                                    cik_ent, dates_dec, M, N, validite_mois=15)
    return out


# ---------------------------------------------------------------- facteurs, secteurs, thèmes
# lecteurs FRED et alignement à la date de décision : une seule définition (ig/donnees/en_main.py), doublon identique
# retiré le 09/12/2026 (agent nettoyeur)
from ig.donnees.en_main import _a_la_date, _fred  # noqa: E402,F401


# DEC-86 : facteurs supplémentaires. Séries de marché (non révisées) : (série FRED, log ?, retard en jours).
FACTEURS_MARCHE = {"gaz": ("DHHNGSP", True, 0), "cuivre": ("PCOPPUSDM", True, 35), "euro": ("DEXUSEU", True, 0),
                   "yen": ("DEXJPUS", True, 0), "yuan": ("DEXCHUS", True, 0), "taux_3m": ("DGS3MO", False, 0),
                   "taux_2a": ("DGS2", False, 0)}
# séries macro RÉVISÉES : lues au millésime ALFRED connu à la décision (série, log ?)
# comparaison Bloomberg/OpenBB (08/12/2026) : volatilité implicite (Cboe) et positionnement des spéculateurs (CFTC)
FACTEURS_VOL = ["vol_skew", "vol_vvix", "vol_pente"]
FACTEURS_CFTC = ["cftc_sp500", "cftc_ust10", "cftc_wti", "cftc_or", "cftc_usd"]


def _cboe(nom):
    """Clôtures quotidiennes d'un indice Cboe (donnees/brut/cboe_vol/<nom>.csv : DATE MM/JJ/AAAA, CLOSE ou <nom>)."""
    f = chemin("donnees", "brut", "cboe_vol", nom + ".csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    col = "CLOSE" if "CLOSE" in d.columns else nom
    s = pd.Series(pd.to_numeric(d[col], errors="coerce").values,
                  index=pd.to_datetime(d["DATE"], format="%m/%d/%Y", errors="coerce"))
    return s[s.index.notna()].dropna().sort_index()


def _cftc(marche):
    """Position nette des non-commerciaux / open interest, indexée par la date de PUBLICATION prudente (mardi + 7 j)."""
    f = chemin("donnees", "derive", "cftc_positions.parquet")
    if not os.path.exists(f):
        return None
    d = pd.read_parquet(f)
    d = d[d["marche"] == marche]
    return pd.Series(d["net"].values, index=pd.DatetimeIndex(d["publication"])).sort_index()


FACTEURS_MACRO = {"inflation": ("CPIAUCSL", True), "inflation_sj": ("PCEPILFE", True), "emploi": ("PAYEMS", True),
                  "chomage": ("UNRATE", False), "production": ("INDPRO", True), "ventes_detail": ("RSAFS", True),
                  "logement": ("HOUST", True), "salaires": ("AHETPI", True), "confiance": ("UMCSENT", False),
                  "conditions_fin": ("NFCI", False), "m2": ("M2SL", True)}


def variation_millesime(serie, dates_dec, log=False):
    """Pour chaque décision : dernière observation − précédente, toutes deux lues dans le MILLÉSIME connu ce jour-là
    (realtime_start ≤ décision < realtime_end) : la nouvelle information du mois, sans mélanger deux millésimes."""
    f = chemin("donnees", "brut", "alfred", serie + ".parquet")
    out = np.full(len(dates_dec), np.nan)
    if not os.path.exists(f):
        return out
    v = pd.read_parquet(f).dropna(subset=["valeur"])
    v["date"] = pd.to_datetime(v["date"])
    v["rs"] = pd.to_datetime(v["realtime_start"])
    v["re"] = pd.to_datetime(v["realtime_end"].replace("9999-12-31", "2262-01-01"))
    for a, dd in enumerate(pd.DatetimeIndex(dates_dec)):
        w = v[(v["rs"] <= dd) & (v["re"] > dd)].sort_values("date")
        if len(w) < 2:
            continue
        x1, x0 = w["valeur"].iloc[-1], w["valeur"].iloc[-2]
        out[a] = (np.log(x1 / x0) if log and x1 > 0 and x0 > 0 else (np.nan if log else x1 - x0))
    return out


def _courbure_tresor(dates_dec):
    """Courbure de la courbe des taux du Trésor (2 × 5 ans − 2 ans − 10 ans, en points), dernier jour connu."""
    fs = sorted(glob.glob(chemin("donnees", "brut", "tresor_us", "par_yield_*.csv")))
    if not fs:
        return np.full(len(dates_dec), np.nan)
    t = pd.concat([pd.read_csv(f_) for f_ in fs], ignore_index=True)
    t["Date"] = pd.to_datetime(t["Date"], format="%m/%d/%Y", errors="coerce")
    t = t.dropna(subset=["Date"]).drop_duplicates("Date").set_index("Date").sort_index()
    c = 2 * pd.to_numeric(t["5 Yr"], errors="coerce") - pd.to_numeric(t["2 Yr"], errors="coerce") - \
        pd.to_numeric(t["10 Yr"], errors="coerce")
    return _a_la_date(c.dropna(), dates_dec)


def facteurs_mensuels(dates_dec):
    """Variations mensuelles des facteurs économiques, connues à chaque décision."""
    niv = {
        "taux_10a": _a_la_date(_fred("DGS10"), dates_dec),
        "pente": _a_la_date(_fred("T10Y2Y"), dates_dec),
        "credit": _a_la_date(_fred("BAA10Y"), dates_dec),
        "petrole": np.log(_a_la_date(_fred("DCOILWTICO"), dates_dec)),
        "vix": _a_la_date(_fred("VIXCLS"), dates_dec),
    }
    # dollar large : TWEXBMTH (mensuel, jusqu'en 2019) raccordé à DTWEXBGS (quotidien, depuis 2006) par les variations
    d1 = _fred("DTWEXBGS")
    d0 = _fred("TWEXBMTH")
    lv1 = np.log(_a_la_date(d1, dates_dec))
    lv0 = np.log(_a_la_date(d0, dates_dec, retard_jours=35))
    niv["dollar"] = np.where(np.isfinite(lv1), lv1, lv0)
    niv["courbure"] = _courbure_tresor(dates_dec)                                  # DEC-91
    for k, (serie, lg, retard) in FACTEURS_MARCHE.items():                        # DEC-86
        x = _a_la_date(_fred(serie), dates_dec, retard_jours=retard)
        niv[k] = np.log(np.where(x > 0, x, np.nan)) if lg else x
    # Cboe : clôture du jour de décision (comme VIXCLS) ; pente = log(VIX 3 mois / VIX) ; CFTC : dernier rapport publié
    niv["vol_skew"] = _a_la_date(_cboe("SKEW"), dates_dec)
    niv["vol_vvix"] = np.log(_a_la_date(_cboe("VVIX"), dates_dec))
    with np.errstate(all="ignore"):
        niv["vol_pente"] = np.log(_a_la_date(_cboe("VIX3M"), dates_dec) / _a_la_date(_cboe("VIX"), dates_dec))
    for k in FACTEURS_CFTC:
        niv[k] = _a_la_date(_cftc(k[5:]), dates_dec)
    var = {k: np.r_[np.nan, np.diff(v)] for k, v in niv.items()}
    # raccord : pas de variation calculée à cheval sur les deux sources du dollar
    bascule = np.isfinite(lv1) & ~np.isfinite(np.r_[np.nan, lv1[:-1]])
    var["dollar"][bascule] = np.nan
    for k, (serie, lg) in FACTEURS_MACRO.items():                                 # DEC-86 : millésimes
        var[k] = variation_millesime(serie, dates_dec, lg)
    return var


def rendements_secteurs(dates_dec):
    """Rendements mensuels pondérés par la capitalisation des 49 secteurs (Kenneth French), en fraction."""
    z = zipfile.ZipFile(chemin("donnees", "brut", "french", "49_Industry_Portfolios_CSV.zip"))
    lignes = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    i0 = next(k for k, l_ in enumerate(lignes) if "Average Value Weighted Returns -- Monthly" in l_)
    rows = []
    for l_ in lignes[i0 + 2:]:
        p = [x.strip() for x in l_.split(",")]
        if len(p) < 50 or not re.fullmatch(r"\d{6}", p[0]):
            break
        rows.append([p[0]] + [float(x) for x in p[1:50]])
    d = pd.DataFrame(rows).set_index(0)
    d.index = pd.PeriodIndex([pd.Period(x[:4] + "-" + x[4:], "M") for x in d.index])
    d = d.replace([-99.99, -999.0], np.nan) / 100.0
    per = pd.PeriodIndex(pd.DatetimeIndex(dates_dec), freq="M")
    return d.reindex(per).values                                   # [M, 49]


THEMES = {"theme_valeur": {"valuation"}, "theme_momentum": {"momentum", "long term reversal"},
          "theme_rentabilite": {"profitability", "profitability alt", "earnings growth"},
          "theme_investissement": {"investment", "investment alt", "asset composition"},
          "theme_accruals": {"accruals", "composite accounting"},
          "theme_financement": {"external financing", "leverage"},
          "theme_liquidite": {"liquidity", "volume"}, "theme_risque": {"risk", "volatility", "default risk"}}


def rendements_themes(dates_dec):
    """Rendement mensuel de chaque thème = moyenne des rendements long-short des signaux OSAP de la catégorie."""
    w = pd.read_parquet(glob.glob(chemin("donnees", "brut", "osap", "*", "*", "PredictorLSretWide.parquet"))[0])
    w["date"] = pd.to_datetime(w["date"])
    doc = pd.read_csv(chemin("donnees", "brut", "osap", "SignalDoc.csv"))
    cat = dict(zip(doc["Acronym"], doc["Cat.Economic"].fillna("").str.lower()))
    per = pd.PeriodIndex(pd.DatetimeIndex(dates_dec), freq="M")
    w.index = pd.PeriodIndex(w["date"], freq="M")
    out = {}
    for th, cats in THEMES.items():
        sig = [c for c in w.columns if cat.get(c) in cats]
        out[th] = (w[sig].mean(axis=1) / 100.0).reindex(per).values if sig else np.full(len(per), np.nan)
    # DEC-88 : 13 grappes JKP (États-Unis, jusqu'en 2024-12 ; ensuite manquant), en plus des 8 thèmes OSAP
    pj = chemin("donnees", "derive", "jkp_themes_mensuels.parquet")
    if os.path.exists(pj):
        j = pd.read_parquet(pj)
        j.index = pd.PeriodIndex(j.index, freq="M")
        for c in j.columns:
            out["theme_jkp_" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")] = j[c].reindex(per).values
    # DEC-91 : AQR, États-Unis — faible bêta (BAB, Frazzini & Pedersen 2014) et qualité (QMJ, Asness et al. 2019),
    # mensuels jusqu'en 2026 (couvrent la validation et le test, contrairement à JKP)
    for nom, fichier, feuille in (("theme_aqr_bab", "Betting-Against-Beta-Equity-Factors-Monthly.xlsx", "BAB Factors"),
                                  ("theme_aqr_qmj", "Quality-Minus-Junk-Factors-Monthly.xlsx", "QMJ Factors")):
        pa = chemin("donnees", "brut", "aqr", fichier)
        if not os.path.exists(pa):
            continue
        x = pd.read_excel(pa, sheet_name=feuille, header=18, usecols=["DATE", "USA"]).dropna()
        x.index = pd.PeriodIndex(pd.to_datetime(x["DATE"], format="%m/%d/%Y"), freq="M")
        out[nom] = pd.to_numeric(x["USA"], errors="coerce").reindex(per).values
    return out


def _betas(Y, x, a, fen=60, mini=24):
    """Bêta de chaque colonne de Y[a-fen+1..a] sur x (même fenêtre), en ignorant les manquants."""
    lo = max(0, a - fen + 1)
    y = Y[lo:a + 1]
    xv = x[lo:a + 1] if x.ndim == 1 else x[lo:a + 1]
    if x.ndim == 1:
        xv = np.broadcast_to(xv[:, None], y.shape)
    ok = np.isfinite(y) & np.isfinite(xv)
    n = ok.sum(0)
    ym = np.where(ok, y, 0).sum(0) / np.maximum(n, 1)
    xm = np.where(ok, xv, 0).sum(0) / np.maximum(n, 1)
    cov = np.where(ok, (y - ym) * (xv - xm), 0).sum(0)
    var = np.where(ok, (xv - xm) ** 2, 0).sum(0)
    b = np.where((n >= mini) & (var > 0), cov / np.where(var > 0, var, 1), np.nan)
    return b


def expositions(R, rm, secteur, dates_dec):
    """R [M, N] : rendements mensuels passés des titres (le rendement du mois a est connu à la décision a) ;
    rm [M] : rendement du marché ; secteur [M, N] : indice FF49 daté. Bêtas du rendement hors marché sur 60 mois."""
    M, N = R.shape
    Rx = R - rm[:, None]
    fac = facteurs_mensuels(dates_dec)
    ind = rendements_secteurs(dates_dec) - rm[:, None]
    th = rendements_themes(dates_dec)
    out = {"expo_" + k: np.full((M, N), np.nan) for k in fac}
    out.update({"expo_secteur": np.full((M, N), np.nan)})
    out.update({"expo_" + k: np.full((M, N), np.nan) for k in th})
    for a in range(M):
        if a < 23:
            continue
        for k, x in fac.items():
            out["expo_" + k][a] = _betas(Rx, x, a)
        for k, x in th.items():
            out["expo_" + k][a] = _betas(Rx, x, a)
        s = secteur[a]
        X = np.full((M, N), np.nan)
        okS = s >= 0
        X[:, okS] = ind[:, s[okS]]
        out["expo_secteur"][a] = _betas(Rx, X, a)
    return out


def contexte(dates_dec):
    """Nœuds facteurs économiques supplémentaires (niveau et variation sur 12 mois), échelles proches de l'unité."""
    dd = pd.DatetimeIndex(dates_dec)
    c = {}
    cr = _a_la_date(_fred("BAA10Y"), dd)
    c["ecart_credit"] = cr / 3.0
    c["ecart_credit_var12"] = (cr - _a_la_date(_fred("BAA10Y"), dd - pd.DateOffset(years=1))) / 1.0
    for nom, serie, retard in (("petrole_12m", "DCOILWTICO", 0), ("cuivre_12m", "PCOPPUSDM", 35),
                               ("yuan_12m", "DEXCHUS", 0)):
        s = _fred(serie)
        v = _a_la_date(s, dd, retard)
        v0 = _a_la_date(s, dd - pd.DateOffset(years=1), retard)
        c[nom] = np.log(v / v0) * 2
    d1, d0 = _fred("DTWEXBGS"), _fred("TWEXBMTH")
    v = np.where(np.isfinite(_a_la_date(d1, dd)), _a_la_date(d1, dd), np.nan)
    v0 = _a_la_date(d1, dd - pd.DateOffset(years=1))
    w = np.log(_a_la_date(d0, dd, 35) / _a_la_date(d0, dd - pd.DateOffset(years=1), 35))
    c["dollar_12m"] = np.where(np.isfinite(v) & np.isfinite(v0), np.log(v / v0), w) * 5
    return {k: np.nan_to_num(np.asarray(x, float)).astype(np.float32) for k, x in c.items()}
