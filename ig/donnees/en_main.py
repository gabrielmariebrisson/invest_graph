"""Attributs et arêtes tirés de données DÉJÀ EN MAIN, jusque-là non branchées (donnees/BASES_MANQUANTES.md, 🟡).

Chaque fonction ne lit que des faits publiés avant la date de décision et renvoie des valeurs brutes [M, N] (le
panneau les classe en rangs du mois et ajoute la présence). Datation : acceptation du dépôt (Notes, 8-K), portefeuille
13F + 45 jours, communiqué S&P du jour.

  valorisation_pe     T-07 : score LBO, croissance implicite (DCF inversé), ROIC, BFR / CA
  surprise_resultats  T-15 : SUE (résultat trimestriel − même trimestre un an plus tôt, / écart-type des 8 derniers)
  regions             §6 : part du CA en Europe, en Asie, dans les Amériques hors États-Unis
  taux_variable       T-08 : part de la dette à taux variable (instruments avec marge sur un taux de référence)
  segments            T-07 : nombre de segments, concentration du CA, dispersion des marges (conglomérats)
  derives             §6 : notionnels de couverture change / taux / matières premières rapportés au CA ou à la dette
  banques_et_contrats T-10 / T-11 : banques prêteuses (Notes + 8-K 1.01 / 2.03, membres ou non) ; arêtes « contrats »
  detenteurs          §6 fonds : rotation et flux moyens des détenteurs 13F
  annonces_indice     T-15 : annonce de sortie du S&P 500 (communiqués S&P)
  differenciation     §7 : similarité totale TNIC avec les concurrents (1 − différenciation)
  contexte_etat       nœud État : dépenses fédérales et dette publique (FRED, publiées avec retard)
  fluidite            §7 (DEC-82) : fluidité du marché de produits (Hoberg, Phillips & Prabhala 2014)
  inities             T-15 (DEC-82) : achats et ventes d'initiés sur le marché libre (formulaires 4, SEC)
  ritter              T-14 (DEC-82) : mois depuis l'IPO, âge, capital-risque, double classe (Jay Ritter)
  contexte_gpr        contexte (DEC-82) : risque géopolitique (Caldara & Iacoviello)
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from ig import chemin

VALIDITE_JOURS = 460      # un fait annuel reste valable jusqu'au dépôt suivant (≤ 15 mois)


def courant(df, jours=200):
    """Faits de la PÉRIODE DU DÉPÔT seulement (audit d'échantillon du 29/11/2026) : un 10-K publie aussi les valeurs
    des exercices passés pour comparaison ; quand l'élément a disparu (client sous 10 %, segment cédé, dette
    remboursée), seule la valeur ancienne reste et « la date la plus récente du dépôt » la prenait pour actuelle.
    Garde les faits dont la période se termine au plus `jours` jours avant l'acceptation (10-K : ≤ 90 jours)."""
    dd = pd.to_datetime(df["ddate"].astype(str), format="%Y%m%d", errors="coerce")
    acc = pd.to_datetime(df["accepted"], errors="coerce")
    return df[(acc - dd) <= pd.Timedelta(days=jours)]


def _par_depot(df, val, cik_ent, dates_dec, M, N, validite=VALIDITE_JOURS):
    """df (cik, accepted, val) → [M, N] : dernière valeur acceptée strictement avant la décision, ≤ `validite` jours."""
    out = np.full((M, N), np.nan)
    dd = pd.DatetimeIndex(dates_dec).values
    df = df.dropna(subset=[val])
    # une entité peut avoir PLUSIEURS CIK (ancien CIK + holding, predecesseurs.csv) : les dépôts de tous ses CIK sont
    # réunis AVANT de chercher le dernier ; écrire la colonne CIK par CIK laissait le dernier écraser les autres, NaN
    # compris (BLK 0 mois d'effectifs au lieu de 156, DIS 38 au lieu de 121 ; E22, 08/12/2026)
    ciks_de = {}
    for c, ents in cik_ent.items():
        for i in ents:
            ciks_de.setdefault(i, set()).add(int(c))
    par_cik = {int(c): g for c, g in df.groupby("cik")}
    for i, cs in ciks_de.items():
        gs = [par_cik[c] for c in sorted(cs) if c in par_cik]        # ordre fixe : à dépôt égal, résultat stable
        if not gs:
            continue
        g = (gs[0] if len(gs) == 1 else pd.concat(gs)).sort_values("accepted", kind="stable")
        t = g["accepted"].values.astype("datetime64[ns]")
        k = np.searchsorted(t, dd, side="left") - 1
        ok = (k >= 0) & ((dd - t[np.maximum(k, 0)]) <= np.timedelta64(validite, "D"))
        out[:, i] = np.where(ok, g[val].values[np.maximum(k, 0)], np.nan)
    return out


def _fred(nom):
    f = chemin("donnees", "brut", "fred", nom + ".csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"])
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna().set_index("date")["v"].sort_index()


def _a_la_date(s, dates_dec, retard_jours=0):
    """Dernière valeur connue à chaque décision (séries de marché : le jour même ; mensuelles : avec retard)."""
    if s is None:
        return np.full(len(dates_dec), np.nan)
    dd = pd.DatetimeIndex(dates_dec) - pd.Timedelta(days=retard_jours)
    k = np.searchsorted(s.index.values, dd.values, side="right") - 1
    return np.where(k >= 0, s.values[np.maximum(k, 0)], np.nan)


# ------------------------------------------------------------------ T-07 valorisation (méthodes du private equity)
def valorisation_pe(E, ev, ebitda, fcf, dette, tresor, dates_dec, banque):
    """Score LBO, croissance implicite, ROIC, BFR / CA. `banque` [M, N] : sociétés financières (EBITDA sans sens)."""
    M, N = ev.shape
    dgs10 = _a_la_date(_fred("DGS10"), dates_dec) / 100
    baa = dgs10 + _a_la_date(_fred("BAA10Y"), dates_dec) / 100
    out = {}
    with np.errstate(all="ignore"):
        # LBO : 50 % de dette au taux BAA + 2 pts, remboursée par le FCF (après intérêts) sur 5 ans, revente au même
        # valeur d'entreprise ; rendement annuel des fonds propres. EBITDA ≤ 0 ou société financière : sans objet
        taux = (baa + 0.02)[:, None] * np.ones((1, N))
        D = 0.5 * ev
        for _ in range(5):              # intérêts non couverts par le FCF : ajoutés à la dette
            D = np.maximum(D - (fcf - taux * D), 0)
        fp_sortie = ev - D
        lbo = np.where(fp_sortie > 0, (np.maximum(fp_sortie, 0) / (0.5 * ev)) ** (1 / 5) - 1, -1.0)
        ok = (ebitda > 0) & (ev > 0) & np.isfinite(fcf) & ~banque
        out["score_lbo"] = np.where(ok, np.clip(lbo, -1, 2), np.nan)
        # DCF inversé (Gordon) : croissance g telle que VE = FCF (1 + g) / (r − g), r = taux 10 ans + 5 pts
        r = (dgs10 + 0.05)[:, None] * np.ones((1, N))
        g = (ev * r - fcf) / (ev + fcf)
        out["croissance_implicite"] = np.where((fcf > 0) & (ev > 0) & ~banque, np.clip(g, -0.2, 0.5), np.nan)
        # ROIC = résultat opérationnel après impôt / (fonds propres + dette − trésorerie)
        t_imp = np.clip(np.where(E["pretax"] > 0, E["tax"] / E["pretax"], 0.21), 0, 0.5)
        t_imp = np.where(np.isfinite(t_imp), t_imp, 0.21)
        capital = E["eq"] + np.nan_to_num(dette) - np.nan_to_num(tresor)
        out["roic"] = np.where((capital > 0) & ~banque, np.clip(E["oi"] * (1 - t_imp) / capital, -2, 2), np.nan)
        bfr = np.nan_to_num(E["creances"]) + np.nan_to_num(E["stocks"]) - np.nan_to_num(E["fourn"])
        a_bfr = np.isfinite(E["creances"]) | np.isfinite(E["stocks"])
        out["bfr_ca"] = np.where(a_bfr & (E["rev"] > 0) & ~banque, np.clip(bfr / E["rev"], -2, 2), np.nan)
    return out


# ------------------------------------------------------------------ T-15 surprise de résultats (sans consensus)
def _sel_cle(faits_cik, cle):
    from ig.donnees.sec import _sel                      # DataFrame des faits ou sec.ParCle (même contenu)
    return _sel(faits_cik, cle)


def sue_cik(faits_cik, dates):
    """SUE à chaque date : (résultat du dernier trimestre publié − même trimestre un an plus tôt) / écart-type de ces
    écarts sur les 8 trimestres précédents (au moins 4) ; modèle de marche aléatoire saisonnière (Bernard & Thomas)."""
    q = _sel_cle(faits_cik, "ni").sort_values("fin")[["fin", "valeur", "disponible"]]
    q = q.drop_duplicates("fin").reset_index(drop=True)
    n = len(dates)
    if len(q) < 9:
        return np.full(n, np.nan)
    fins = q["fin"].values.astype("datetime64[D]")
    v = q["valeur"].values
    d = np.full(len(q), np.nan)
    for i in range(len(q)):
        j = np.where(np.abs((fins[:i] - (fins[i] - np.timedelta64(365, "D"))).astype(int)) <= 25)[0]
        if len(j):
            d[i] = v[i] - v[j[-1]]
    s = np.full(len(q), np.nan)
    for i in range(len(q)):
        h = d[max(0, i - 8):i]
        h = h[np.isfinite(h)]
        if len(h) >= 4 and np.std(h) > 0 and np.isfinite(d[i]):
            s[i] = d[i] / np.std(h)
    disp = q["disponible"].values.astype("datetime64[ns]")
    out = np.full(n, np.nan)
    for k, dd in enumerate(pd.DatetimeIndex(dates).values):
        ok = np.where(disp < dd)[0]
        if len(ok):
            i = ok[np.argmax(fins[ok])]
            if (dd - disp[i]) <= np.timedelta64(120, "D"):
                out[k] = np.clip(s[i], -10, 10)
    return out


# ------------------------------------------------------------------ §6 régions
EUROPE = {"Europe", "EMEA", "EuropeMiddleEastAndAfrica", "GB", "DE", "FR", "IT", "NL", "CH", "ES", "IE", "BE", "SE",
          "OtherEurope", "WesternEurope", "EuropeanUnion", "UnitedKingdom", "Germany", "France"}
ASIE = {"AsiaPacific", "Asia", "CN", "JP", "KR", "SG", "TW", "IN", "AU", "HK", "MY", "TH", "China", "Japan",
        "AsiaPacificExcludingJapan", "GreaterChina", "OtherAsiaPacific", "RestOfAsiaPacific", "APAC"}
AMERIQUES = {"CA", "MX", "BR", "LatinAmerica", "SouthAmerica", "OtherAmericas", "AR", "CL", "CO", "Canada",
             "CentralAndSouthAmerica", "LatinAmericaAndCaribbean"}


ZONES = {"Europe", "EMEA", "EuropeMiddleEastAndAfrica", "EuropeMiddleEastAfrica", "WesternEurope", "EuropeanUnion",
         "AsiaPacific", "Asia", "APAC", "AsiaPacificExcludingJapan", "LatinAmerica", "SouthAmerica",
         "CentralAndSouthAmerica", "LatinAmericaAndCaribbean", "OtherAmericas"}
EUROPE |= {"EuropeMiddleEastAfrica"}


def regions(cik_ent, dates_dec, M, N):
    """Part du CA par grande région, annuelle. Une seule source par dépôt (axe géographique, sinon segments d'activité
    nommés comme des régions : Apple) ; dans une région, la zone d'ensemble publiée (Europe, EMEA, Asie-Pacifique) ou, à
    défaut, la somme des pays ; date = la clôture la plus récente du dépôt ; dénominateur = CA annuel du même exercice."""
    g = pd.read_parquet(chemin("donnees", "derive", "notes_geo.parquet"))
    g["source"] = "geo"
    g["m"] = g["membre"].str.replace("Member$", "", regex=True).str.split(":").str[-1]
    sp_ = chemin("donnees", "derive", "notes_segments.parquet")
    if os.path.exists(sp_):
        sg = pd.read_parquet(sp_, columns=["adsh", "cik", "accepted", "ddate", "tag", "membre", "value", "qtrs", "axe",
                                            "segments"])
        sg = sg[(sg["axe"] != "DerivativeInstrumentRisk") & (sg["qtrs"].astype(str) == "4")
                & ~sg["tag"].str.contains("OperatingIncome") & (sg["segments"].str.count("=") == 1)]
        sg["m"] = sg["membre"].str.replace(r"(Segment|Member|Operating)+$", "", regex=True)
        sg = sg[sg["m"].isin(EUROPE | ASIE | AMERIQUES)]
        sg["source"] = "seg"
        g = pd.concat([g, sg[["adsh", "cik", "accepted", "ddate", "tag", "membre", "value", "m", "source"]]],
                      ignore_index=True)
    g["cik"] = g["cik"].astype(int)
    g["accepted"] = pd.to_datetime(g["accepted"], errors="coerce")
    g = courant(g)
    g["fin"] = pd.to_datetime(g["ddate"].astype(str), format="%Y%m%d", errors="coerce")
    f = pd.read_parquet(chemin("donnees", "derive", "sec_faits.parquet"))
    ca = f[f["cle"] == "rev_a"][["cik", "fin", "valeur"]].drop_duplicates(["cik", "fin"])
    ca["fin"] = pd.to_datetime(ca["fin"])
    g = g.merge(ca, on=["cik", "fin"], how="inner")          # valeurs ANNUELLES (date = clôture d'exercice)
    g = g[g["fin"] == g.groupby("adsh")["fin"].transform("max")]
    g = g.drop_duplicates(["adsh", "source", "m"])
    out = {}
    for nom, groupe in [("part_ca_europe", EUROPE), ("part_ca_asie", ASIE), ("part_ca_ameriques_hors_usa", AMERIQUES)]:
        x = g[g["m"].isin(groupe)]
        lignes = []
        for (_adsh, cik, acc), y in x.groupby(["adsh", "cik", "accepted"]):
            vs = []
            for _, w in y.groupby("source"):           # une valeur par source, la plus complète est gardée
                z = w[w["m"].isin(ZONES)]
                vs.append(z["value"].max() if len(z) else w["value"].sum())
            v = max(vs)
            lignes.append((cik, acc, v / y["valeur"].iloc[0] if y["valeur"].iloc[0] > 0 else np.nan))
        x = pd.DataFrame(lignes, columns=["cik", "accepted", "part"])
        x = x[(x["part"] >= 0) & (x["part"] <= 1.0)]
        out[nom] = _par_depot(x, "part", cik_ent, dates_dec, M, N)
    return out


# ------------------------------------------------------------------ T-08 dette à taux variable
def taux_variable(cik_ent, dates_dec, M, N):
    n = pd.read_parquet(chemin("donnees", "derive", "notes_liens.parquet"),
                        columns=["adsh", "cik", "accepted", "form", "tag", "ddate", "value", "axe", "membre", "uom"])
    n = n[n["axe"].isin(["DebtInstrument", "LongtermDebtType"]) & n["form"].isin(["10-K", "10-K/A"])]
    n["cik"] = n["cik"].astype(int)
    n["accepted"] = pd.to_datetime(n["accepted"], errors="coerce")
    var = n[n["tag"].str.startswith("DebtInstrumentBasisSpreadOnVariableRate")][["adsh", "membre"]].drop_duplicates()
    var["variable"] = True
    m = n[n["tag"].isin(["DebtInstrumentCarryingAmount", "LongTermDebt"]) & (n["uom"] == "USD") & (n["value"] > 0)]
    m = courant(m)
    m = m[m["ddate"] == m.groupby("adsh")["ddate"].transform("max")]
    m = m.sort_values("value").drop_duplicates(["adsh", "membre"], keep="last")
    m = m.merge(var, on=["adsh", "membre"], how="left")
    m["variable"] = m["variable"].fillna(False).astype(bool)
    a = m.groupby(["adsh", "cik", "accepted"]).apply(
        lambda x: x.loc[x["variable"], "value"].sum() / x["value"].sum() if len(x) >= 2 else np.nan,
        include_groups=False).rename("part").reset_index()
    return {"part_dette_taux_variable": _par_depot(a, "part", cik_ent, dates_dec, M, N)}


# ------------------------------------------------------------------ T-07 segments, §6 dérivés
def segments_et_derives(E, cik_ent, dates_dec, M, N):
    s = pd.read_parquet(chemin("donnees", "derive", "notes_segments.parquet"))
    s["cik"] = s["cik"].astype(int)
    s["accepted"] = pd.to_datetime(s["accepted"], errors="coerce")
    out = {}
    # segments : faits annuels (4 trimestres), segment seul (éventuellement « segments opérationnels »), dernière date
    seg = s[(s["axe"] != "DerivativeInstrumentRisk") & (s["qtrs"].astype(str) == "4") & (s["uom"] == "USD")]
    seg = seg[~seg["segments"].str.contains(r"(?:ProductOrService|Geographical|Range|LegalEntity|MajorCustomers)=")]
    seg = seg[~seg["segments"].str.contains(r"ConsolidationItems=(?!OperatingSegments)")]
    seg = seg[~seg["membre"].str.contains(r"Corporate|Elimination|Reconcil|Unallocated|AllOther|Other", case=False)]
    seg = courant(seg)
    seg = seg[seg["ddate"] == seg.groupby("adsh")["ddate"].transform("max")]
    ca = seg[~seg["tag"].str.contains("OperatingIncome")].sort_values("value").drop_duplicates(
        ["adsh", "membre"], keep="last")
    ca = ca[ca["value"] > 0]
    ro = seg[seg["tag"].str.contains("OperatingIncome")].drop_duplicates(["adsh", "membre"], keep="last")
    lignes = []
    for (adsh, cik, acc), g in ca.groupby(["adsh", "cik", "accepted"]):
        w = g["value"].values / g["value"].sum()
        mg = g.merge(ro[ro["adsh"] == adsh][["membre", "value"]].rename(columns={"value": "ro"}), on="membre")
        marges = (mg["ro"] / mg["value"]).clip(-2, 2)
        lignes.append((cik, acc, len(g), float((w ** 2).sum()), float(marges.std()) if len(marges) >= 2 else np.nan))
    d = pd.DataFrame(lignes, columns=["cik", "accepted", "n", "hhi", "disp"])
    out["nb_segments"] = np.log1p(_par_depot(d, "n", cik_ent, dates_dec, M, N))
    out["concentration_segments"] = _par_depot(d, "hhi", cik_ent, dates_dec, M, N)
    out["dispersion_marges_segments"] = _par_depot(d, "disp", cik_ent, dates_dec, M, N)
    # dérivés : notionnel par type de risque, dernière date du dépôt
    der = s[(s["axe"] == "DerivativeInstrumentRisk") & (s["uom"] == "USD") & s["tag"].str.contains("Notional")]
    der = courant(der)
    der = der[der["ddate"] == der.groupby("adsh")["ddate"].transform("max")]
    types = {"change": r"Foreign|Currency|FX", "taux": r"InterestRate", "matieres": r"Commodit|Energy|Fuel|Metal"}
    for nom, motif in types.items():
        x = der[der["membre"].str.contains(motif, case=False)]
        x = x.groupby(["adsh", "cik", "accepted"])["value"].max().reset_index()   # actif et passif : pas de double
        out["_notionnel_" + nom] = _par_depot(x, "value", cik_ent, dates_dec, M, N)
    with np.errstate(all="ignore"):
        rev = np.where(E["rev"] > 0, E["rev"], np.nan)
        out["couverture_change_ca"] = np.clip(out.pop("_notionnel_change") / rev, 0, 5)
        out["couverture_matieres_ca"] = np.clip(out.pop("_notionnel_matieres") / rev, 0, 5)
        dette = np.nan_to_num(E["dlt"]) + np.nan_to_num(E["dct"])
        out["couverture_taux_dette"] = np.clip(out.pop("_notionnel_taux") / np.where(dette > 0, dette, np.nan), 0, 5)
    return out


# ------------------------------------------------------------------ T-10 / T-11 banques prêteuses et contrats
BANQUE_NOM = re.compile(r"BANK|BANC|BANCO|N A$|SECURITIES|CAPITAL MARKETS|TRUST|MIZUHO|MUFG|SUMITOMO|BARCLAYS|HSBC|"
                        r"BNP|SOCIETE GENERALE|DEUTSCHE|CREDIT SUISSE|UBS|RBC|ROYAL BANK|TORONTO DOMINION|SCOTIA|"
                        r"MORGAN|GOLDMAN|CITI|FARGO|CHASE|LENDING", re.I)


_VIDE = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "PLC", "LLC", "LP", "HOLDINGS", "HOLDING", "GROUP", "THE",
         "DE", "NEW", "OF", "AND", "INTERNATIONAL", "NV", "SA", "AG", "INCORPORATED"}


def _liste_mots(n):
    return [w for w in re.findall(r"[A-Z0-9]+", (n or "").upper()) if w not in _VIDE and len(w) > 1]


def _mots(n):
    return set(_liste_mots(n))


def noms_sec(ciks):
    """CIK → liste des noms SEC (actuel puis anciens), chacun en liste ordonnée de mots significatifs."""
    import zipfile
    import orjson
    out = {}
    with zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip")) as z:
        for k in {int(x) for x in ciks}:
            try:
                j = orjson.loads(z.read("CIK%010d.json" % k))
                out[k] = [_liste_mots(j["name"])] + [_liste_mots(f["name"]) for f in j.get("formerNames", [])]
            except KeyError:
                out[k] = []
    return out


def auto_mention(c):
    """Contrepartie de 8-K reconnue par le PROPRE nom du déclarant, actuel ou ancien (D3 bis du 30/11/2026 : « Dun &
    Bradstreet » rattaché à Moody's, ancien nom de Moody's ; scissions et fusions Altria → PMI, HP → HPE, JCI → Tyco).
    189 lignes sur 14 397 : pas une relation entre deux sociétés."""
    ns = noms_sec(c["cik"])
    def soi(n, noms):
        m = _mots(n)
        # inclusion (pas égalité) même pour un nom d'un seul mot : la relecture du 30/11 signalait « Apple » ⊂ « Apple
        # Hospitality REIT », mais l'égalité perdait 78 vraies auto-mentions sur 189 (TE Connectivity / Covidien ← Tyco,
        # Scripps Networks ← E.W. Scripps, T-Mobile ← MetroPCS, RTX ← Raytheon…) et aucun faux cas n'existe dans les données
        return bool(m) and any(m <= set(x) for x in noms)
    return pd.Series([soi(n, ns.get(int(a), [])) for a, n in zip(c["cik"], c["nom"])], index=c.index, dtype=bool)


def filiale_du_groupe(citation, cik, cik_cible, ns):
    """Vrai si la citation dit que la contrepartie est filiale du déclarant, ou l'inverse (« Cimarex …, a subsidiary of
    the Company », « Vontier …, a wholly-owned subsidiary of Fortive », « Altera …, a wholly owned subsidiary of
    Intel ») ; « Avago …, a subsidiary of Broadcom » (tiers) ou la filiale du déclarant signant avec un tiers restent.
    Seul le PREMIER mot distinctif de chaque nom compte : « NATIONAL », « ENERGY », « RESOURCES », partagés par des
    sociétés sans lien (First Horizon / MetLife Bank, Dominion / CONSOL, Denbury / Burlington), ne suffisent pas."""
    t = citation if isinstance(citation, str) else ""
    # clé = 2 premiers mots distinctifs (1 si le nom n'en a qu'un) : « UNITED », « FIRST », « GENERAL » seuls ne
    # suffisent pas (relecture du 30/11 : United Rentals / United Technologies)
    src = [tuple(x[:2]) for x in ns.get(int(cik), []) if x]
    cib = [tuple(x[:2]) for x in ns.get(int(cik_cible), []) if x]
    for m in re.finditer(r"\b(?:a|an|which is a|its)\s+(?:[\w-]+,?\s+){0,4}?subsidiary\s+of\s+", t, re.I):
        enfant = set(re.findall(r"[A-Z0-9]+", t[max(0, m.start() - 90):m.start()].upper()))
        parent_t = t[m.end():m.end() + 60]
        parent = set(re.findall(r"[A-Z0-9]+", parent_t.upper()))
        dans = lambda cles, mots_: any(set(k) <= mots_ for k in cles)
        p_src = bool(re.match(r"(?:the\s+)?(?:Company|Registrant|Parent)\b", parent_t, re.I)) or dans(src, parent)
        if (p_src and dans(cib, enfant)) or (dans(cib, parent) and dans(src, enfant)):
            return True
    return False


def banques_et_contrats(cik_ent, dates_dec, M, N):
    """banques prêteuses distinctes sur 15 mois (Notes : membres ET non membres ; 8-K 1.01 / 2.03 : membres) ;
    contrats : contreparties non bancaires des 8-K 1.01, liste (cik, cik_cible, acceptation) pour les arêtes."""
    from ig.donnees.liens_nommes import cle
    n = pd.read_parquet(chemin("donnees", "derive", "notes_liens.parquet"),
                        columns=["cik", "accepted", "axe", "membre"])
    n = n[n["axe"] == "LineOfCreditFacility"].drop_duplicates()
    n["nom"] = n["membre"].map(cle)
    n = n[n["nom"].str.contains(BANQUE_NOM)]
    n["cik"] = n["cik"].astype(int)
    n["accepted"] = pd.to_datetime(n["accepted"], errors="coerce")
    c = pd.read_parquet(chemin("donnees", "derive", "contreparties_8k.parquet"))
    c["accepted"] = pd.to_datetime(c["acceptation"], errors="coerce", utc=True).dt.tz_localize(None)
    soi = auto_mention(c)
    # rôle de prêteur lu dans le contexte (scripts/extraire_contreparties_8k.role_preteur) : souscripteur, trustee,
    # couverture, règlement exclus (section C lot 5, 08/12/2026)
    pret = c["preteur"].fillna(False).astype(bool) if "preteur" in c else c["banque"]
    b8 = c[c["banque"] & pret & ~soi][["cik", "accepted", "cik_cible"]].rename(columns={"cik_cible": "nom"})
    b8["nom"] = "CIK" + b8["nom"].astype(str)
    from ig.donnees.liens_nommes import ALIAS
    alias = {cle(a): cle(b) for a, b in ALIAS.items() if b}
    n["nom"] = n["nom"].map(lambda x: alias.get(x, x))
    toutes = pd.concat([n[["cik", "accepted", "nom"]], b8], ignore_index=True).dropna()
    out = np.full((M, N), np.nan)
    dd = pd.DatetimeIndex(dates_dec)
    for cik, g in toutes.groupby("cik"):
        ents = cik_ent.get(int(cik))
        if not ents:
            continue
        t = g["accepted"].values.astype("datetime64[ns]")
        for a in range(M):
            ok = (t < dd.values[a]) & (t >= (dd[a] - pd.DateOffset(months=15)).to_datetime64())
            if ok.any():
                for i in ents:
                    out[a, i] = g.loc[ok, "nom"].nunique()
    op = c["operation"] if "operation" in c else pd.Series(False, index=c.index)
    nc = (~c["banque"]) & (c["item"] == "1.01")
    contrats = c[nc & ~op & ~soi][["cik", "cik_cible", "accepted", "acc"]].dropna(subset=["cik", "cik_cible", "accepted"])
    # DEC-97 : montant lu par Fino1 (scripts/fino1_contrats.py, citation vérifiée), 0 si inconnu
    pf = chemin("donnees", "derive", "fino1_contrats.parquet")
    contrats["montant_usd"] = 0.0
    if os.path.exists(pf):
        f0 = pd.read_parquet(pf)
        if "partie" in f0:
            # D3 (29/11) : la moitié des contreparties détectées dans les 8-K n'étaient pas parties au contrat
            # (cible d'un rachat financé, filiale) ; on ne garde que les contrats où Fino1 l'a confirmé (citation)
            ok = f0["partie"].astype(bool).copy()
            # D3 bis (30/11) : contrepartie filiale du déclarant ou l'inverse, lu dans la citation de Fino1
            ns = noms_sec(set(f0["cik"]) | set(f0["cik_cible"]))
            ok &= ~pd.Series([filiale_du_groupe(t, a, b, ns) for t, a, b in
                              zip(f0["citation_partie"], f0["cik"], f0["cik_cible"])], index=f0.index)
            conf = set(zip(f0.loc[ok, "acc"], f0.loc[ok, "cik"].astype(int), f0.loc[ok, "cik_cible"].astype(int)))
            contrats = contrats[[x in conf for x in zip(contrats["acc"], contrats["cik"].astype(int),
                                                        contrats["cik_cible"].astype(int))]].copy()
            contrats["montant_usd"] = 0.0
        f = f0[["acc", "cik", "cik_cible", "montant_usd"]].dropna()
        f = f.groupby(["acc", "cik", "cik_cible"])["montant_usd"].max()
        k_ = list(zip(contrats["acc"], contrats["cik"].astype(int), contrats["cik_cible"].astype(int)))
        contrats["montant_usd"] = [float(f.get(x, 0.0)) for x in k_]
    # opérations annoncées (fusion, rachat, scission) : événement des DEUX sociétés, importance ½ par mois, 12 mois
    evt = np.zeros((M, N), np.float32)
    ops = c[nc & op][["cik", "cik_cible", "accepted"]].dropna()
    for c1, c2, t_ in ops.itertuples(index=False):
        for i in set(cik_ent.get(int(c1), [])) | set(cik_ent.get(int(c2), [])):
            age = (dd - t_).days.values
            ok = (age > 0) & (age <= 365)
            evt[ok, i] += (0.5 ** (age[ok] / 30.44)).astype(np.float32)
    return {"banques_preteuses": np.log1p(out), "evt_operation_annoncee": evt}, contrats


# ------------------------------------------------------------------ §6 fonds : détenteurs 13F
def detenteurs(ti, dates_dec, M, N):
    p = chemin("donnees", "derive", "detenteurs_trimestres.parquet")
    out = {"rotation_detenteurs": np.full((M, N), np.nan), "flux_detenteurs": np.full((M, N), np.nan)}
    if not os.path.exists(p):
        return out
    d = pd.read_parquet(p)
    d["visible"] = pd.to_datetime(d["rdate"]) + pd.Timedelta(days=45)
    dd = pd.DatetimeIndex(dates_dec).values
    for tk, g in d.groupby("ticker"):
        i = ti.get(tk)
        if i is None:
            continue
        g = g.sort_values("visible")
        t = g["visible"].values.astype("datetime64[ns]")
        k = np.searchsorted(t, dd, side="right") - 1
        ok = (k >= 0) & ((dd - t[np.maximum(k, 0)]) <= np.timedelta64(200, "D"))
        for col in out:
            out[col][:, i] = np.where(ok, g[col].values[np.maximum(k, 0)], np.nan)
    return out


# ------------------------------------------------------------------ T-15 annonces de sortie du S&P 500
def annonces_indice(ciks, cik_ent, dates_dec, M, N):
    """« X will replace Y (NYSE: YY) in the S&P 500 » (communiqués S&P) : Y annoncé sortant ; ½ par mois, 6 mois.
    Y est identifié par son symbole (table des symboles → CIK), à défaut par son nom."""
    import html
    from ig.donnees.liens_nommes import cle, dictionnaire
    d = dictionnaire(ciks)
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    so = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    sym = {}
    for s_, c_ in list(zip(so["symbole"], so["cik"])) + list(zip(u["symbole"], u["cik"])):
        if pd.notna(c_):
            sym.setdefault(re.sub(r"-\d{6}$", "", str(s_)).replace("-", "."), int(c_))
    motif = re.compile(r"will replace ([^()]{2,90}?)\s*\((?:NYSE|NASD|Nasdaq|NASDAQ|NYSE ?Arca|NYSE ?MKT|AMEX)[^:)]*:"
                       r"\s*([A-Z][A-Z.]{0,6})\)\s*in the S&P 500")
    evts = set()
    for f in sorted(glob.glob(chemin("donnees", "brut", "sp_communiques", "*.html"))):
        date = pd.Timestamp(os.path.basename(f)[:10])
        t = html.unescape(re.sub(r"<[^>]+>", " ", open(f, errors="ignore").read()))
        t = re.sub(r"\s+", " ", t)
        for m in motif.finditer(t):
            c = sym.get(m.group(2))
            if c is None:
                c = d.get(cle(m.group(1)))
            if c:
                evts.add((int(c), date))
    out = np.zeros((M, N), np.float32)
    dd = pd.DatetimeIndex(dates_dec)
    for c, date in evts:
        for i in cik_ent.get(c, []):
            for a in range(M):
                age = (dd[a] - date).days
                if 0 < age <= 183:
                    out[a, i] += 0.5 ** (age / 30.44)
    return {"evt_annonce_sortie_indice": out}


# ------------------------------------------------------------------ §7 différenciation
def differenciation(cik_ent, dates_dec, M, N):
    tn = pd.read_parquet(chemin("donnees", "derive", "tnic_paires.parquet"))
    tot = pd.concat([tn[["annee", "cik1", "score"]].rename(columns={"cik1": "cik"}),
                     tn[["annee", "cik2", "score"]].rename(columns={"cik2": "cik"})])
    tot = tot.groupby(["cik", "annee"])["score"].sum().reset_index()
    out = np.full((M, N), np.nan)
    an_max = int(tot["annee"].max())
    for a, d in enumerate(pd.DatetimeIndex(dates_dec)):
        an = an_10k_publie(d)          # DEC-82 : était d.year − 1 dès janvier (10-K pas encore déposés : look-ahead)
        if an > an_max:
            continue
        x = tot[tot["annee"] == an]
        for c, v in zip(x["cik"], x["score"]):
            for i in cik_ent.get(int(c), []):
                out[a, i] = v
    return {"similarite_totale_concurrents": out}


# ------------------------------------------------------------------ nœud État (contexte)
def contexte_etat(dates_dec):
    """Dépenses fédérales (variation sur un an) et dette publique / PIB, trimestrielles : publiées ~1 mois après."""
    dep = _fred("FGEXPND")
    det = _fred("GFDEGDQ188S")
    d1 = _a_la_date(dep, dates_dec, 120)
    d0 = _a_la_date(dep, pd.DatetimeIndex(dates_dec) - pd.DateOffset(years=1), 120)
    with np.errstate(all="ignore"):
        return {"depenses_federales_12m": np.nan_to_num(d1 / d0 - 1),
                "dette_publique_pib": np.nan_to_num(_a_la_date(det, dates_dec, 120) / 100)}


# ------------------------------------------------------------------ T-11 sans LLM : « Lazy Prices »
def lazy_prices(cik_ent, dates_dec, M, N):
    """Similarité du 10-K avec celui de l'année précédente (Cohen, Malloy & Nguyen 2020), EDGAR-CORPUS (→ 2020),
    datée au dépôt, valable 15 mois. Faible = la société a beaucoup changé son rapport (signal baissier)."""
    p = chemin("donnees", "derive", "lazy_prices.parquet")
    cols = {"similarite_10k": "sim_tout", "similarite_10k_risques": "sim_1a", "similarite_10k_gestion": "sim_7",
            "variation_longueur_10k": "var_longueur"}
    if not os.path.exists(p):
        return {k: np.full((M, N), np.nan) for k in cols}
    d = pd.read_parquet(p).rename(columns={"depot": "accepted"})
    d["accepted"] = pd.to_datetime(d["accepted"])
    return {k: _par_depot(d[["cik", "accepted", v]], v, cik_ent, dates_dec, M, N) for k, v in cols.items()}


# ------------------------------------------------------------------ DEC-82 (28/11/2026) : téléchargements gratuits
def _gvkey_cik(cik_ent):
    lien = pd.read_csv(chemin("donnees", "brut", "farr", "gvkey_ciks.csv"), dtype={"gvkey": str})
    lien["gvkey"] = lien["gvkey"].astype(int)
    lien = lien[lien["cik"].isin(set(cik_ent))].drop_duplicates(["gvkey", "cik"])
    return lien.groupby("gvkey")["cik"].first().to_dict()


def an_10k_publie(d):
    """Exercice y utilisable à partir du 1er juillet y+1 (10-K de l'exercice y déposés), comme les arêtes TNIC."""
    return d.year - 1 if d.month >= 7 else d.year - 2


def fluidite(cik_ent, dates_dec, M, N):
    """§7 menace concurrentielle : fluidité du marché de produits (Hoberg, Phillips & Prabhala 2014), par exercice."""
    import zipfile
    p = chemin("donnees", "brut", "hoberg_phillips", "FluidityData.zip")
    out = np.full((M, N), np.nan)
    if not os.path.exists(p):
        return {"fluidite_produits": out}
    with zipfile.ZipFile(p) as z:
        d = pd.read_csv(z.open("FluidityData.txt"), sep="\t")
    g2c = _gvkey_cik(cik_ent)
    d["cik"] = d["gvkey"].map(g2c)
    d = d.dropna(subset=["cik", "prodmktfluid"])
    an_max = int(d["year"].max())
    par_an = {an: g for an, g in d.groupby("year")}
    for a, dd in enumerate(pd.DatetimeIndex(dates_dec)):
        an = min(an_10k_publie(dd), an_max)
        for c, v in zip(par_an.get(an, d.iloc[:0])["cik"], par_an.get(an, d.iloc[:0])["prodmktfluid"]):
            for i in cik_ent.get(int(c), []):
                out[a, i] = v
    return {"fluidite_produits": out}


def inities(cik_ent, dates_dec, M, N, cap, fenetre_jours=182):
    """T-15 : achats (P) et ventes (S) d'initiés sur le marché libre, formulaires 4 déposés dans les `fenetre_jours`
    jours avant la décision (date de DÉPÔT, strictement avant) ; valeur / capitalisation et nombre d'acheteurs.
    0 si l'émetteur dépose des formulaires sans transaction de marché ; NaN si aucun formulaire connu."""
    p = chemin("donnees", "derive", "insiders_transactions.parquet")
    pr = chemin("donnees", "derive", "insiders_roles.parquet")
    noms = ("achats_inities_6m", "ventes_inities_6m", "acheteurs_inities_6m")
    out = {k: np.full((M, N), np.nan) for k in noms}
    if not os.path.exists(p):
        return out
    tr = pd.read_parquet(p)
    ro = pd.read_parquet(pr, columns=["cik_emetteur", "depot"])
    dd = pd.DatetimeIndex(dates_dec)
    debut = ro.groupby("cik_emetteur")["depot"].min()          # premier formulaire connu de l'émetteur
    w = pd.Timedelta(days=fenetre_jours)
    # par ENTITÉ, tous ses CIK réunis (ancien CIK + holding) : l'écriture CIK par CIK laissait le dernier écraser les
    # autres, NaN compris (08/12/2026)
    ciks_de = {}
    for c_, ents_ in cik_ent.items():
        if int(c_) in debut.index:
            for i in ents_:
                ciks_de.setdefault(i, set()).add(int(c_))
    groupes = {}
    for i, cs in ciks_de.items():
        groupes.setdefault(frozenset(cs), []).append(i)
    tr_par = dict(tuple(tr.groupby("cik_emetteur", sort=False)))     # un filtre par groupe au lieu d'un par entité
    for cs, ents in groupes.items():
        d0 = min(debut[c_] for c_ in cs)
        g = tr[tr["cik_emetteur"].isin(cs)] if len(cs) > 1 else tr_par.get(next(iter(cs)), tr.iloc[:0])
        if len(cs) > 1:        # une même transaction déposée sous l'ancien CIK et sous la holding ne compte qu'une fois
            g = g.loc[~g[["depot", "code", "valeur"]].assign(p=g["cik_personnes"].map(lambda l: tuple(sorted(l))))
                      .duplicated()]
        couvert = dd > d0
        vals = {k: np.where(couvert, 0.0, np.nan) for k in noms}
        # fenêtre [décision − w, décision) découpée par recherche binaire sur les dépôts triés (ordre d'origine conservé
        # à date égale) au lieu d'un masque pandas par mois (10 % de la reconstruction, profil du 09/12/2026)
        g = g.sort_values("depot", kind="stable")
        dep = g["depot"].values
        for a in np.where(couvert)[0]:
            lo = np.searchsorted(dep, (dd[a] - w).to_datetime64(), side="left")
            hi = np.searchsorted(dep, dd[a].to_datetime64(), side="left")
            if hi <= lo:
                continue
            h = g.iloc[lo:hi]
            achat = h["code"] == "P"
            vals["achats_inities_6m"][a] = h.loc[achat, "valeur"].sum()
            vals["ventes_inities_6m"][a] = h.loc[~achat, "valeur"].sum()
            vals["acheteurs_inities_6m"][a] = len({x for l in h.loc[achat, "cik_personnes"] for x in l})
        for i in ents:
            for k in noms:
                out[k][:, i] = vals[k]
    with np.errstate(all="ignore"):
        cp = np.where(cap > 0, cap, np.nan)
        out["achats_inities_6m"] = out["achats_inities_6m"] / cp
        out["ventes_inities_6m"] = out["ventes_inities_6m"] / cp
    return out


def age_wikidata(cik_ent, dates_dec, M, N):
    """Repli de `age_entreprise` (E7, 29/11/2026) : date de fondation Wikidata (P571 « inception ») reliée par le CIK SEC
    (P5531) ; donnees/brut/wikidata/cik_fondation.csv. Plusieurs dates (prédécesseurs) → la plus ancienne. Une date
    de fondation est connue de tout temps : pas de fuite. Couvre les sociétés absentes de Ritter (IPO avant 1975)."""
    p = chemin("donnees", "brut", "wikidata", "cik_fondation.csv")
    out = np.full((M, N), np.nan)
    if not os.path.exists(p):
        return out
    w = pd.read_csv(p, dtype=str)
    w = w[w["cik"].str.fullmatch(r"\d+", na=False)]
    w["an"] = pd.to_numeric(w["fondation"].str[:4], errors="coerce")
    w = w.dropna(subset=["an"])
    w = w[(w["an"] > 1600) & (w["an"] < 2030)]
    an = w.groupby(w["cik"].astype(int))["an"].min()
    ans = pd.DatetimeIndex(dates_dec).year.values
    # par entité : année de fondation la plus ANCIENNE parmi ses CIK (ancien CIK + holding : la holding récente
    # n'est pas plus jeune que la société ; avant, le dernier CIK lu l'emportait ; 08/12/2026)
    fond = {}
    for c, ents in cik_ent.items():
        if int(c) in an.index:
            for i in ents:
                fond[i] = min(fond.get(i, 9999), an[int(c)])
    for i, a0 in fond.items():
        v = ans - a0
        out[:, i] = np.where(v >= 0, v, np.nan)
    return out


def liens_texte():
    """D1 / E14 (29/11/2026) : clients et fournisseurs nommés dans le TEXTE des 10-K (EDGAR-CORPUS, 2004-2020) et des
    notes (txt.tsv, 2009-2026), relation confirmée par Fino1 avec citation vérifiée et sens décidé par la grammaire
    (scripts/fino1_clients_texte.py). Même forme que liens_nommes (type « client » : cik = fournisseur, cik_cible =
    client). Part : celle des ventes du fournisseur quand le texte la donne ; lien « fournisseur » (la société achète à
    X) sans part → 0,05 (sous les parts publiées ≥ 10 %). Date : dépôt du 10-K de l'exercice (acceptation pour les
    notes ; EDGAR-CORPUS : date de dépôt de l'exercice `annee`, sinon fin d'exercice + 100 jours)."""
    import sys
    sys.path.insert(0, chemin("scripts"))
    morceaux = []
    for f, date_col in (("clients_texte.parquet", None), ("clients_notes.parquet", "acceptation")):
        p = chemin("donnees", "derive", f)
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p)
        d = d[d["relation"].isin(["customer", "supplier"])].copy()
        if d.empty:
            continue
        if date_col and date_col in d:
            d["accepted"] = pd.to_datetime(d[date_col], errors="coerce")
        else:
            from lazy_prices import dates_10k
            dt = dates_10k(set(d["cik"].astype(int)))
            # conversion en une fois (un pd.Timestamp par ligne : 8,6 % de la reconstruction, profil du 09/12/2026)
            cles_ = list(zip(d["cik"].astype(int), d["annee"].astype(int)))
            d["accepted"] = pd.to_datetime([dt[k_] if k_ in dt else pd.Timestamp(k_[1], 12, 31) + pd.Timedelta(days=100)
                                            for k_ in cles_])
        cl = d["relation"] == "customer"
        out = pd.DataFrame({"type": "client",
                            "cik": np.where(cl, d["cik"], d["cik_cible"]).astype(int),
                            "cik_cible": np.where(cl, d["cik_cible"], d["cik"]).astype(int),
                            "accepted": d["accepted"].values,
                            "part": np.where(cl, d["part_ventes_pct"].astype(float) / 100.0, 0.05),
                            "source": "texte_10k" if f.startswith("clients_texte") else "texte_notes"})
        morceaux.append(out.dropna(subset=["accepted"]))
    if not morceaux:
        return pd.DataFrame(columns=["type", "cik", "cik_cible", "accepted", "part", "source"])
    return pd.concat(morceaux, ignore_index=True)


def ritter(ent_permno, dates_dec, M, N):
    """T-14 : IPO (Jay Ritter, IPO-age.xlsx, 1975 →) par PERMNO : mois depuis l'IPO, âge depuis la fondation, IPO
    soutenue par du capital-risque, double classe d'actions. Faits connus au prospectus, donc avant la décision."""
    p = chemin("donnees", "brut", "ritter", "IPO-age.xlsx")
    noms = ("mois_depuis_ipo", "age_entreprise", "ipo_capital_risque", "ipo_double_classe")
    out = {k: np.full((M, N), np.nan) for k in noms}
    if not os.path.exists(p) or not ent_permno:
        return out
    r = pd.read_excel(p)
    r["permno"] = pd.to_numeric(r["CRSP Perm"], errors="coerce")
    r["date_ipo"] = pd.to_datetime(r["offer date"].astype(str), format="%Y%m%d", errors="coerce")
    r = r.dropna(subset=["permno", "date_ipo"]).sort_values("date_ipo").drop_duplicates("permno", keep="last")
    r = r.set_index("permno")
    dd = pd.DatetimeIndex(dates_dec)
    for i, pm in ent_permno.items():
        if pm not in r.index:
            continue
        x = r.loc[pm]
        apres = dd >= x["date_ipo"]
        out["mois_depuis_ipo"][:, i] = np.where(apres, (dd - x["date_ipo"]).days / 30.44, np.nan)
        fo = pd.to_numeric(x["Founding"], errors="coerce")
        if np.isfinite(fo) and 1600 < fo <= x["date_ipo"].year:
            out["age_entreprise"][:, i] = np.where(apres, dd.year - fo, np.nan)
        for k, col in (("ipo_capital_risque", "VC"), ("ipo_double_classe", "Dual")):
            v = pd.to_numeric(x[col], errors="coerce")
            if v in (0, 1, 2):
                out[k][:, i] = np.where(apres, float(v >= 1), np.nan)
    return out


def contexte_gpr(dates_dec):
    """Risque géopolitique (Caldara & Iacoviello 2022), mensuel : le mois m paraît début m+1, donc une décision fin m
    lit m−1. Niveau / 100, actes et menaces, variation sur 12 mois (log)."""
    p = chemin("donnees", "brut", "gpr", "data_gpr_export.dta")
    dd = pd.DatetimeIndex(dates_dec)
    if not os.path.exists(p):
        return {}
    g = pd.read_stata(p).set_index("month").sort_index()
    mois = (dd.to_period("M") - 1).to_timestamp()
    v = {k: g[k].reindex(mois).values.astype(float) for k in ("GPR", "GPRA", "GPRT")}
    v12 = g["GPR"].reindex((dd.to_period("M") - 13).to_timestamp()).values.astype(float)
    with np.errstate(all="ignore"):
        c = {"gpr": v["GPR"] / 100, "gpr_actes": v["GPRA"] / 100, "gpr_menaces": v["GPRT"] / 100,
             "gpr_var12": np.log(v["GPR"] / v12)}
    return {k: np.nan_to_num(x).astype(np.float32) for k, x in c.items()}


def contexte_cape(dates_dec, retard_mois=6):
    """État du nœud S&P 500 (DEC-89) : CAPE recalculé sans anticipation à partir des séries de Shiller — prix réel du
    mois précédant la décision / moyenne des bénéfices réels sur 120 mois finissant `retard_mois` mois avant (les
    bénéfices trimestriels du S&P paraissent avec retard ; Shiller les interpole). CAPE / 30 et rendement du bénéfice."""
    p = chemin("donnees", "brut", "shiller", "ie_data.xls")
    dd = pd.DatetimeIndex(dates_dec)
    if not os.path.exists(p):
        return {}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = pd.read_excel(p, sheet_name="Data", header=None, skiprows=8, usecols=[0, 7, 10])
    x.columns = ["date", "prix_reel", "benefice_reel"]
    x = x[pd.to_numeric(x["date"], errors="coerce").notna()].copy()
    an = x["date"].astype(float)
    x["mois"] = [pd.Period(year=int(a_), month=int(round((a_ - int(a_)) * 100)) or 10, freq="M") for a_ in an]
    x = x.set_index("mois")[["prix_reel", "benefice_reel"]].apply(pd.to_numeric, errors="coerce")
    e10 = x["benefice_reel"].rolling(120, min_periods=120).mean()
    cape, rdt = np.full(len(dd), np.nan), np.full(len(dd), np.nan)
    for a, d in enumerate(dd):
        m = d.to_period("M")
        pr = x["prix_reel"].get(m - 1, np.nan)
        e = e10.get(m - retard_mois, np.nan)
        if np.isfinite(pr) and np.isfinite(e) and e > 0:
            cape[a], rdt[a] = pr / e, e / pr
    return {"cape": np.nan_to_num(cape / 30).astype(np.float32), "cape_rendement": np.nan_to_num(rdt * 10).astype(np.float32)}


def _pib_millesimes(dates_dec):
    """Pour chaque décision : croissance sur un an (log) du PIB réel par trimestre civil, dans le millésime ALFRED
    connu ce jour-là (GDPC1). {indice de décision: Series(Period trimestre → croissance)}."""
    f = chemin("donnees", "brut", "alfred", "GDPC1.parquet")
    if not os.path.exists(f):
        return {}
    v = pd.read_parquet(f).dropna(subset=["valeur"])
    v["date"] = pd.to_datetime(v["date"])
    v["rs"] = pd.to_datetime(v["realtime_start"])
    v["re"] = pd.to_datetime(v["realtime_end"].replace("9999-12-31", "2262-01-01"))
    out = {}
    for a, dd in enumerate(pd.DatetimeIndex(dates_dec)):
        w = v[(v["rs"] <= dd) & (v["re"] > dd)].sort_values("date")
        if len(w) < 8:
            continue
        s = pd.Series(np.log(w["valeur"].values), index=pd.PeriodIndex(w["date"], freq="Q"))
        out[a] = (s - s.shift(4)).dropna()
    return out


def beta_ventes_pib(faits_cik, dates, pib, fenetre=20, mini=12):
    """§6 canal cycle (DEC-92) : bêta de la croissance sur un an du chiffre d'affaires TRIMESTRIEL sur celle du PIB réel,
    sur les `fenetre` derniers trimestres publiés avant la décision (au moins `mini`), PIB du millésime connu ce jour-là.
    Un trimestre de l'entreprise n'entre que si le PIB de son trimestre civil était déjà publié."""
    q = _sel_cle(faits_cik, "rev").sort_values("fin")[["fin", "valeur", "disponible"]]
    q = q.drop_duplicates("fin").reset_index(drop=True)
    n = len(dates)
    out = np.full(n, np.nan)
    if len(q) < mini + 4:
        return out
    fins = pd.to_datetime(q["fin"]).values.astype("datetime64[D]")
    v = q["valeur"].values.astype(float)
    g = np.full(len(q), np.nan)
    for i in range(len(q)):
        j = np.where(np.abs((fins[:i] - (fins[i] - np.timedelta64(365, "D"))).astype(int)) <= 25)[0]
        if len(j) and v[i] > 0 and v[j[-1]] > 0:
            g[i] = np.log(v[i] / v[j[-1]])
    trim = pd.PeriodIndex(pd.to_datetime(q["fin"]), freq="Q")
    disp = pd.to_datetime(q["disponible"]).values.astype("datetime64[ns]")
    for k, dd in enumerate(pd.DatetimeIndex(dates).values):
        p = pib.get(k)
        if p is None:
            continue
        ok = np.where((disp < dd) & np.isfinite(g))[0][-fenetre:]
        if len(ok) < mini:
            continue
        x = p.reindex(trim[ok]).values
        y = g[ok]
        m = np.isfinite(x)
        if m.sum() < mini or np.var(x[m]) <= 0:
            continue
        out[k] = np.clip(np.cov(x[m], y[m])[0, 1] / np.var(x[m], ddof=1), -20, 20)
    return out


TEXTE_10K = ["avantage_marque", "avantage_brevets", "avantage_reseau", "avantage_cout", "avantage_reglementaire",
             "client_etat"]


def texte_10k(cik_ent, dates_dec, M, N):
    """§7 source de l'avantage, §6 canal État (DEC-95) : fréquences de mots de la section 1 du 10-K (dictionnaires de
    scripts/lazy_prices.py), datées par le DÉPÔT du 10-K, valables 15 mois (EDGAR-CORPUS → 2020, 10-K récents ensuite)."""
    p = chemin("donnees", "derive", "texte_10k.parquet")
    if not os.path.exists(p):
        return {k: np.full((M, N), np.nan) for k in TEXTE_10K}
    d = pd.read_parquet(p).rename(columns={"depot": "accepted"})
    d["accepted"] = pd.to_datetime(d["accepted"])
    return {k: _par_depot(d[["cik", "accepted", k]], k, cik_ent, dates_dec, M, N) for k in TEXTE_10K}


# SIC (code de la SEC) → secteur NAICS de la QCEW. Pas de table de concordance locale : règles par division SIC,
# sous-secteur à 3 chiffres pour l'industrie manufacturière (la plus représentée dans le S&P 500) ; 08/12/2026.
_SIC2_NAICS3 = {20: "311", 21: "312", 22: "313", 23: "315", 24: "321", 25: "337", 26: "322", 27: "323", 28: "325",
                29: "324", 30: "326", 31: "316", 32: "327", 33: "331", 34: "332", 35: "333", 36: "335", 37: "336",
                38: "334", 39: "339"}


def sic_vers_naics(sic):
    """Code SIC (nombre) → (code NAICS à 3 chiffres ou None, secteur NAICS à 2 chiffres au format QCEW) ; None si
    inconnu. Règles par division SIC ; exceptions à 3-4 chiffres : informatique et électronique (357, 366, 367 → 334),
    audio (365 → 334), instruments médicaux et optique (384, 385 → 339), logiciels (7372 → 51), services informatiques (737x → 54), télécoms (48 → 51),
    restauration (58 → 72), immobilier (65, 6798 → 53)."""
    if sic is None or not np.isfinite(sic) or sic <= 0:
        return None
    s = int(sic)
    s2, s3 = s // 100, s // 10
    if 20 <= s2 <= 39:
        n3 = "334" if s3 in (357, 365, 366, 367) else "339" if s3 in (384, 385) else _SIC2_NAICS3[s2]
        return n3, "31-33"
    if s2 <= 9:
        return None, "11"
    if s2 <= 14:
        return None, "21"
    if s2 <= 17:
        return None, "23"
    if 40 <= s2 <= 47:
        return None, "48-49"
    if s2 == 48:
        return None, "51"
    if s2 == 49:
        return None, "22"
    if s2 in (50, 51):
        return None, "42"
    if s2 == 58:
        return None, "72"
    if 52 <= s2 <= 59:
        return None, "44-45"
    if s2 == 65 or s == 6798:
        return None, "53"
    if 60 <= s2 <= 67:
        return None, "52"
    if s2 == 70:
        return None, "72"
    if s == 7372:
        return None, "51"
    if s3 == 737:
        return None, "54"
    if s2 == 73:
        return None, "56"
    if s2 == 78:
        return None, "51"
    if s2 == 79:
        return None, "71"
    if s2 in (80, 83):
        return None, "62"
    if s2 == 82:
        return None, "61"
    if s2 == 87:
        return None, "54"
    if s2 in (72, 75, 76):
        return None, "81"
    return None, "99" if s2 == 99 else None


QCEW = ["qcew_croissance_salaire", "qcew_croissance_emploi", "qcew_pression_salariale"]


def qcew(sic_v, effectifs_par_mdollar, dates_dec, M, N):
    """§6 canal main-d'œuvre (plan/09 ; 08/12/2026) : croissance sur un an du salaire moyen et de l'emploi du secteur
    NAICS de l'entreprise (QCEW nationale, privé ; scripts/extraire_qcew.py), dernière année PUBLIÉE avant la décision
    (année N visible au 1er décembre N+1) ; sous-secteur à 3 chiffres s'il existe, sinon secteur à 2 chiffres.
    qcew_pression_salariale = croissance des salaires × effectifs_par_mdollar (une hausse des salaires pèse d'autant
    plus que l'entreprise emploie de salariés par dollar de CA)."""
    p = chemin("donnees", "derive", "qcew_secteurs.parquet")
    if not os.path.exists(p):
        return {k: np.full((M, N), np.nan) for k in QCEW}
    q = pd.read_parquet(p).sort_values("annee")
    q["c_sal"] = q.groupby("naics")["salaire_moyen"].transform(lambda s: np.log(s / s.shift()))
    q["c_emp"] = q.groupby("naics")["emploi"].transform(lambda s: np.log(s / s.shift()))
    q["annee_prec"] = q.groupby("naics")["annee"].shift()
    q.loc[q["annee"] - q["annee_prec"] != 1, ["c_sal", "c_emp"]] = np.nan       # pas d'écart de plus d'un an
    # NAICS 2022 : le secteur 51 (information) est redécoupé (511, 515 → 513, 516…) ; la croissance 2021 → 2022 mêle
    # deux périmètres (salaire −5,0 % puis +6,5 % en 2023 ; relecture du 08/12/2026)
    q.loc[(q["annee"] == 2022) & (q["naics"] == "51"), ["c_sal", "c_emp"]] = np.nan
    table = {(r.naics, r.annee): (r.c_sal, r.c_emp) for r in q.itertuples()}
    pub = q.drop_duplicates("annee").set_index("annee")["publication"].sort_index()
    dd = pd.DatetimeIndex(dates_dec)
    an_connu = np.array([pub.index[pub.values < d].max() if (pub.values < d).any() else -1 for d in dd.values])
    sal = np.full((M, N), np.nan)
    emp = np.full((M, N), np.nan)
    # vectorisé (audit du 09/12/2026) : correspondance SIC → NAICS calculée une fois par code SIC distinct, puis
    # recherche par mois sur les codes distincts au lieu d'une boucle Python mois × entités ; résultats identiques
    codes = np.unique(sic_v[np.isfinite(sic_v)])
    naics_ = [sic_vers_naics(v) for v in codes]
    for a in range(M):
        if an_connu[a] < 0:
            continue
        ok = np.isfinite(sic_v[a])
        if not ok.any():
            continue
        vals = np.full((len(codes), 2), np.nan)
        for u, n_ in enumerate(naics_):
            if n_ is None:
                continue
            x = table.get((n_[0], an_connu[a])) if n_[0] else None
            if x is None or not np.isfinite(x[0]):
                x = table.get((n_[1], an_connu[a]))
            if x is not None:
                vals[u] = x
        j = np.searchsorted(codes, sic_v[a, ok])
        sal[a, ok], emp[a, ok] = vals[j, 0], vals[j, 1]
    with np.errstate(all="ignore"):
        pression = sal * effectifs_par_mdollar
    return {"qcew_croissance_salaire": sal, "qcew_croissance_emploi": emp, "qcew_pression_salariale": pression}


def sic_vers_ppi(sic):
    """Code SIC → industrie NAICS à 3 chiffres des PPI du BLS (ppi_industries.parquet) ; None si aucune série.
    Industrie manufacturière : sic_vers_naics ; autres : règles par groupe SIC (08/12/2026)."""
    n = sic_vers_naics(sic)
    if n is None:
        return None
    if n[0]:
        return n[0]
    s = int(sic)
    s2, s3 = s // 100, s // 10
    regles = {13: "211", 10: "212", 12: "212", 14: "212", 40: "482", 42: "484", 44: "483", 45: "481", 46: "486",
              47: "488", 50: "423", 51: "424", 52: "444", 53: "455", 54: "445", 55: "441", 56: "458", 70: "721",
              62: "523", 63: "524", 64: "524"}
    if s3 == 138:
        return "213"
    if s2 == 49:
        return "221" if s3 in (491, 493) else "486" if s3 == 492 else None
    if s2 == 48:
        return "517" if s3 in (481, 482, 489) else "516" if s3 in (483, 484) else None
    if s3 == 591:
        return "456"
    if s3 == 806:
        return "622"
    return regles.get(s2)


PPI = ["ppi_croissance_12m", "ppi_pression_prix"]


def ppi(sic_v, qcew_salaire, dates_dec, M, N, retard_mois=6):
    """§6 canal prix (comparaison Bloomberg/OpenBB, 08/12/2026) : croissance sur 12 mois de l'indice des prix à la
    production de l'industrie de l'entreprise (BLS, scripts/extraire_ppi.py), mois m − `retard_mois` (le fichier ne
    garde que la dernière valeur, révisée jusqu'à 4-5 mois : 6 mois de retard, relecture du 09/12/2026).
    ppi_pression_prix = croissance des prix de vente de l'industrie − croissance des salaires du secteur (QCEW)."""
    p = chemin("donnees", "derive", "ppi_industries.parquet")
    if not os.path.exists(p):
        return {k: np.full((M, N), np.nan) for k in PPI}
    d = pd.read_parquet(p)
    piv = d.pivot_table(index="mois", columns="naics3", values="indice")
    piv.index = pd.PeriodIndex(piv.index, freq="M")
    piv = piv.sort_index()
    cr = np.log(piv / piv.shift(12))
    out = np.full((M, N), np.nan)
    # vectorisé (audit du 09/12/2026) : industrie PPI calculée une fois par code SIC distinct ; résultats identiques
    codes = np.unique(sic_v[np.isfinite(sic_v)])
    cols_ = {c: k for k, c in enumerate(cr.columns)}
    col_u = np.array([cols_.get(sic_vers_ppi(v), -1) for v in codes])
    crv = cr.values
    for a in range(M):
        m = pd.Period(pd.Timestamp(dates_dec[a]), "M") - retard_mois
        if m not in cr.index:
            continue
        ligne = crv[cr.index.get_loc(m)]
        ok = np.isfinite(sic_v[a])
        j = col_u[np.searchsorted(codes, sic_v[a, ok])]
        v_ = np.where(j >= 0, ligne[np.maximum(j, 0)], np.nan)
        out[a, ok] = v_
    with np.errstate(all="ignore"):
        pression = out - qcew_salaire
    return {"ppi_croissance_12m": out, "ppi_pression_prix": pression}


FTD = ["ftd_valeur_cap", "ftd_anormal"]


def ftd(ti, dates_dec, cap, M, N, retard_jours=30, fenetre_jours=30):
    """Défauts de livraison (SEC fails-to-deliver, scripts/extraire_ftd.py ; comparaison Bloomberg/OpenBB,
    08/12/2026) : défauts en dollars réglés dans les `fenetre_jours` jours qui précèdent la date de visibilité
    (décision − `retard_jours`, délai de publication SEC), rapportés à la capitalisation, log(1 + 10 000 × part).
    0 si aucune ligne (sous le seuil de publication) ; NaN avant la couverture (2009-07 + délai).
    ftd_anormal = valeur − moyenne des 12 mois précédents."""
    p = chemin("donnees", "derive", "ftd_quotidien.parquet")
    if not os.path.exists(p):
        return {k: np.full((M, N), np.nan) for k in FTD}
    d = pd.read_parquet(p)
    debut = d["date"].min()
    dd = pd.DatetimeIndex(dates_dec)
    fin_vis = dd - pd.Timedelta(days=retard_jours)
    couvert = fin_vis - pd.Timedelta(days=fenetre_jours) >= debut
    somme = np.full((M, N), np.nan)        # NaN : titre sans CUSIP connu (pas « aucun défaut »)
    ce = pd.read_csv(chemin("donnees", "derive", "cusip_entites.csv"), dtype=str)
    for t_ in set(ce["ticker"]):
        if t_ in ti:
            somme[:, ti[t_]] = 0.0
    for t_, g in d.groupby("ticker"):
        i = ti.get(t_)
        if i is None:
            continue
        cs = np.r_[0.0, np.cumsum(g["valeur_usd"].values)]
        dates = g["date"].values
        hi = np.searchsorted(dates, fin_vis.values, side="right")
        lo = np.searchsorted(dates, (fin_vis - pd.Timedelta(days=fenetre_jours)).values, side="right")
        somme[:, i] = cs[hi] - cs[lo]
    with np.errstate(all="ignore"):
        v = np.log1p(1e4 * somme / np.where(cap > 0, cap, np.nan))
    v[~couvert] = np.nan
    moy = pd.DataFrame(v).shift(1).rolling(12, min_periods=6).mean().values
    return {"ftd_valeur_cap": v, "ftd_anormal": v - moy}


VALEUR_RELATIVE = ["bm", "ep", "sp", "marge_op", "croissance_ca"]


def valeur_relative_tnic(Ff, paires_an, dates_dec, dispo, M, N, cols=VALEUR_RELATIVE, n_min=3):
    """Valeur relative « à la Bloomberg RV » (etat_art/comparaison_bloomberg_openbb.md, 08/12/2026) : écart de chaque
    ratio à la MÉDIANE des concurrents TNIC de l'entreprise (Hoberg-Phillips, toutes les paires de l'année, pas
    seulement les k plus proches), membres disponibles du mois, au moins `n_min` pairs. Datation TNIC : exercice y
    utilisable au 1er juillet y+1 (comme les arêtes « concurrents »). Colonnes « <ratio>_tnic »."""
    out = {c + "_tnic": np.full((M, N), np.nan) for c in cols}
    if not paires_an:
        return out
    an_max = max(paires_an)
    for a in range(M):
        dd = pd.Timestamp(dates_dec[a])
        an = min(dd.year - 1 if dd.month >= 7 else dd.year - 2, an_max)
        if an not in paires_an or not len(paires_an[an][0]):
            continue
        ii, jj, _ = paires_an[an]
        ok = dispo[a, ii] & dispo[a, jj]
        ii, jj = ii[ok], jj[ok]
        if not len(ii):
            continue
        for c in cols:
            x = np.asarray(Ff[c][a], float)
            v = x[jj]
            f = np.isfinite(v)
            if not f.any():
                continue
            g = pd.DataFrame({"i": ii[f], "v": v[f]}).groupby("i")["v"].agg(["median", "size"])
            g = g[g["size"] >= n_min]
            idx = g.index.values
            out[c + "_tnic"][a, idx] = x[idx] - g["median"].values
    return out


def effectifs(E, cik_ent, dates_dec, M, N):
    """§6 canal main-d'œuvre : sensibilité = effectifs / CA (plan/09 §6). Effectifs déclarés dans la section 1 des
    10-K (scripts/effectifs_10k.py), datés par le dépôt, valables 15 mois ; CA annuel connu à la décision.
    `effectifs_par_mdollar` = log(1 + salariés par million de dollars de CA)."""
    p = chemin("donnees", "derive", "effectifs_10k.parquet")
    if not os.path.exists(p):
        return {"effectifs_par_mdollar": np.full((M, N), np.nan)}
    d = pd.read_parquet(p).rename(columns={"depot": "accepted"})
    d["accepted"] = pd.to_datetime(d["accepted"])
    # année lue comme un effectif (« of 2025, 419 employees » → 2 025) : écartée (audit du 29/11/2026)
    d = d[~(d["effectifs"].between(1900, 2035) & d["phrase"].astype(str).str.contains(r"\b(?:19|20)\d\d\b", regex=True)
            & ~d["phrase"].astype(str).str.contains(r"\b\d{1,2},\d{3}\b", regex=True))]
    # sous-total collé au nombre (syndiqués, un site, un pays) : écarté (scripts/effectifs_10k.SOUS_TOTAL)
    from ig.donnees.effectifs_regles import hors_sujet_phrase, sous_total_phrase
    d = d[[not sous_total_phrase(ph, v) for ph, v in zip(d["phrase"], d["effectifs"])]]
    # groupe de salariés qui n'est pas l'effectif (plan social, participants, retraite, pension, diplômes : 88 lignes ;
    # Kroger 2017-2021 empoisonnait la médiane de cohérence et faisait rejeter ses vrais effectifs ; 08/12/2026)
    d = d[[not hors_sujet_phrase(ph, v) for ph, v in zip(d["phrase"], d["effectifs"])]]
    eff = _par_depot(d[["cik", "accepted", "effectifs"]], "effectifs", cik_ent, dates_dec, M, N)
    with np.errstate(all="ignore"):
        rev = np.where(E["rev"] > 0, E["rev"], np.nan) / 1e6
        r = eff / rev
        # cohérence dans le temps : salariés / CA reste stable pour une société (une scission réduit les deux) ; un
        # sous-total pris pour le total (JPMorgan 2018 : « 16,000 employees in the U.K. ») s'écarte de plus de 4× de la
        # médiane de la société → écarté
        lr = np.log(np.where(r > 0, r, np.nan))
        n_ok = np.isfinite(lr).sum(0)
        med = np.where(n_ok >= 24, np.nanmedian(np.where(np.isfinite(lr), lr, np.nan), 0), np.nan)
        hors = np.isfinite(lr) & np.isfinite(med)[None, :] & (np.abs(lr - med[None, :]) > np.log(4))
        r = np.where(hors, np.nan, r)
        return {"effectifs_par_mdollar": np.log1p(np.clip(r, 0, 1000))}


# membres de l'axe BusinessSegments qui ne sont PAS des activités (relecture D4 bis du 30/11/2026 : Cummins
# « NonsegmentItems », General Dynamics « NonGuarantorSubsidiaries » classés en secteurs) : totaux de segments,
# entités juridiques, consolidations, intersegment, ajustements comptables ; ~300 membres sur 6 875
PSEUDO_SEGMENT = (r"^(?:Total|Subtotal|All)?(?:Reportable)?(?:Operating)?Segments?(?:Two|Total|Consolidated|Operating"
                  r"Income|Revenues)?$|^ReportableSegmentsExcluding|^(?:Non)?GuarantorSubsidiaries$|^Consolidat|"
                  r"Consolidated(?:Total|Totals)?$|^ConsolidatedEntit|^Intersegment|^SegmentDiscontinued|^ParentCompany$|"
                  r"^SubsidiaryIssuer$|^ForeignSubsidiaries$|^NonsegmentItems$|Adjustment$")


def somme_des_parties(E, ev, secteur49, dispo, cik_ent, dates_dec, M, N):
    """T-07, plan/09 §3.2 (BASES_MANQUANTES §2.8) : décote de la somme des parties.
    Segments : résultat opérationnel annuel par segment (Notes SEC, axe BusinessSegments, dernier exercice du dépôt,
    hors Corporate / Eliminations / Other), daté par l'acceptation, valable 15 mois. Secteur FF49 du segment : lu par
    Fino1 (scripts/fino1_segments.py) ; à défaut, secteur de l'entreprise. Multiple du secteur au mois m : médiane de
    EV / résultat opérationnel des membres disponibles du secteur (résultat > 0, au moins 3 ; sinon médiane de tous).
    Valeur imputée (Berger & Ofek 1995, adapté) : résultat opérationnel CONSOLIDÉ × Σ w_s × multiple du secteur de s,
    w_s = part du segment dans la somme des résultats positifs des segments. Les résultats de segments excluent les
    frais centraux (siège, R&D non répartie) : sommés tels quels, ils gonflaient la valeur imputée (Apple, Lockheed :
    « décote » de −75 %, qui mesurait les frais non répartis). Segments géographiques exclus (Fino1 / regex GEO :
    « Americas, Europe… » ne sont pas des activités).
    `decote_somme_parties` = EV / valeur imputée − 1 = (EV / résultat) / multiple pondéré − 1, pour ≥ 2 segments
    d'activité à résultat positif et un résultat consolidé positif ; bornée à [−1, 3]."""
    out = np.full((M, N), np.nan)
    s = pd.read_parquet(chemin("donnees", "derive", "notes_segments.parquet"))
    s = s[(s["axe"] == "BusinessSegments") & (s["qtrs"].astype(str) == "4") & (s["uom"] == "USD")
          & s["tag"].str.contains("OperatingIncome")]
    s = s[~s["segments"].str.contains(r"(?:ProductOrService|Geographical|Range|LegalEntity|MajorCustomers)=")]
    s = s[~s["membre"].str.contains(r"Corporate|Elimination|Reconcil|Unallocated|AllOther|Other", case=False)]
    s = s[~s["membre"].str.contains(PSEUDO_SEGMENT, case=False)]
    s = courant(s)
    s = s[s["ddate"] == s.groupby("adsh")["ddate"].transform("max")].drop_duplicates(["adsh", "membre"], keep="last")
    s["cik"] = s["cik"].astype(int)
    s["accepted"] = pd.to_datetime(s["accepted"], errors="coerce")
    pf = chemin("donnees", "derive", "fino1_segments.parquet")
    cls = {}
    if os.path.exists(pf):
        f = pd.read_parquet(pf)
        cls = {(int(c), m): int(x) for c, m, x in zip(f["cik"], f["membre"], f["ff49"])}
        geo = {(int(c), m) for c, m, g in zip(f["cik"], f["membre"], f["geographique"]) if g}
        s = s[[(c, m) not in geo for c, m in zip(s["cik"], s["membre"])]]
    s["ff49"] = [cls.get((c, m), -1) for c, m in zip(s["cik"], s["membre"])]
    dep = s.groupby(["adsh", "cik", "accepted"]).size().reset_index()[["adsh", "cik", "accepted"]]
    dep["fid"] = np.arange(len(dep), dtype=float)
    parts = {}
    par_adsh = {a: g for a, g in s.groupby("adsh")}
    for r in dep.itertuples():
        g = par_adsh[r.adsh]
        parts[int(r.fid)] = (g["ff49"].values, g["value"].values.astype(float))
    fid = _par_depot(dep[["cik", "accepted", "fid"]], "fid", cik_ent, dates_dec, M, N)
    with np.errstate(all="ignore"):
        mult_i = np.where(E["oi"] > 0, ev / E["oi"], np.nan)
    mult_i = np.where(dispo & (mult_i > 0) & (mult_i < 200), mult_i, np.nan)
    for a in range(M):
        med_tout = np.nanmedian(mult_i[a]) if np.isfinite(mult_i[a]).any() else np.nan
        if not np.isfinite(med_tout):
            continue
        mult_s = np.full(50, med_tout)
        for k in range(50):
            x = mult_i[a][secteur49[a] == k]
            x = x[np.isfinite(x)]
            if len(x) >= 3:
                mult_s[k] = np.median(x)
        for i in np.where(dispo[a] & np.isfinite(fid[a]) & np.isfinite(ev[a]) & (E["oi"][a] > 0))[0]:
            sect, oi = parts[int(fid[a, i])]
            ok = oi > 0
            if ok.sum() < 2:
                continue
            sect = np.where(sect[ok] >= 1, sect[ok] - 1, secteur49[a, i])      # FF49 1..49 → indice 0..48
            sect = np.clip(sect, 0, 49).astype(int)
            w = oi[ok] / oi[ok].sum()
            impute = float(E["oi"][a, i] * (w * mult_s[sect]).sum())
            if impute > 0:
                out[a, i] = np.clip(ev[a, i] / impute - 1, -1, 3)
    return {"decote_somme_parties": out}


# DEC-97 : agence fédérale → secteurs Fama-French 49 qu'elle régule (numéros 1–49), plan/09 §6 canal État
AGENCES_SECTEURS = {
    "food-and-drug-administration": [2, 3, 4, 5, 12, 13],
    "environmental-protection-agency": [14, 17, 19, 23, 28, 29, 30, 31, 39],
    "federal-communications-commission": [7, 8, 32],
    "federal-energy-regulatory-commission": [30, 31], "nuclear-regulatory-commission": [31],
    "energy-department": [29, 30, 31],
    "federal-aviation-administration": [24, 41], "national-highway-traffic-safety-administration": [23],
    "federal-motor-carrier-safety-administration": [41], "federal-railroad-administration": [25, 41],
    "pipeline-and-hazardous-materials-safety-administration": [30, 41],
    "securities-and-exchange-commission": [45, 46, 48], "commodity-futures-trading-commission": [48],
    "federal-reserve-system": [45, 48], "comptroller-of-the-currency": [45], "federal-deposit-insurance-corporation": [45],
    "consumer-financial-protection-bureau": [45, 48], "federal-housing-finance-agency": [45, 47],
    "centers-for-medicare-medicaid-services": [11, 12, 13, 46],
    "defense-acquisition-regulations-system": [24, 25, 26], "defense-department": [24, 25, 26],
    "agriculture-department": [1, 2], "food-safety-and-inspection-service": [1, 2],
    "employee-benefits-security-administration": [46], "housing-and-urban-development-department": [18, 47],
    "ocean-energy-management-bureau": [30], "safety-and-environmental-enforcement-bureau": [30],
    "ocean-energy-management-regulation-and-enforcement-bureau": [30], "minerals-management-service": [28, 30],
    "land-management-bureau": [27, 28, 29, 30], "mine-safety-and-health-administration": [27, 28, 29],
}


def regles_secteur(secteur49, dates_dec, M, N):
    """Pression réglementaire du secteur (plan/09 §6 « nouvelles règles ») : règles finales et règles finales
    significatives publiées au Federal Register (scripts/telecharger_federal_register.py) par les agences qui régulent
    le secteur FF49 de l'entreprise (AGENCES_SECTEURS), mois écoulés avant la décision.
    `regles_secteur_12m` = log(1 + règles des 12 derniers mois) − log(1 + règles des 12 mois précédents) ;
    `regles_significatives_secteur_12m` = log(1 + règles significatives des 12 derniers mois). 0 pour un secteur
    sans agence dédiée."""
    p = chemin("donnees", "brut", "federal_register", "regles_mensuelles.parquet")
    out = {"regles_secteur_12m": np.full((M, N), np.nan), "regles_significatives_secteur_12m": np.full((M, N), np.nan)}
    if not os.path.exists(p):
        return out
    d = pd.read_parquet(p)
    d = d[d["agence"].isin(AGENCES_SECTEURS)]
    per = pd.PeriodIndex(pd.DatetimeIndex(dates_dec), freq="M")
    tous = pd.period_range(per.min() - 36, per.max(), freq="M")
    par_s = {t: np.zeros((len(tous), 50)) for t in ("regle", "significative")}
    pos = {str(x): k for k, x in enumerate(tous)}
    for r in d.itertuples():
        if r.type in par_s and r.mois in pos:
            for s_ in AGENCES_SECTEURS[r.agence]:
                par_s[r.type][pos[r.mois], s_ - 1] += r.n
    connus = set(d["mois"])
    for a, m in enumerate(per):
        k = pos[str(m)]                      # mois de la décision exclu : on somme les mois écoulés [k−12, k−1]
        if k < 24 or str(m - 1) not in connus:
            continue
        r12 = par_s["regle"][k - 12:k].sum(0)
        r24 = par_s["regle"][k - 24:k - 12].sum(0)
        s12 = par_s["significative"][k - 12:k].sum(0)
        sec = np.clip(secteur49[a], 0, 49).astype(int)
        ok = (secteur49[a] >= 0) & (secteur49[a] < 49)
        out["regles_secteur_12m"][a] = np.where(ok, np.log1p(r12[sec]) - np.log1p(r24[sec]), np.nan)
        out["regles_significatives_secteur_12m"][a] = np.where(ok, np.log1p(s12[sec]), np.nan)
    return out
