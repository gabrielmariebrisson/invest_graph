"""Comptes SEC XBRL point-in-time des membres du S&P 500 (repris de archive_v2/ig/donnees/sec.py et élargi).

Règles (02 §5, DEC-28) :
- un fait déposé le jour d n'est utilisable que pour une décision prise APRÈS d (disponible < date de décision) ;
- première valeur publiée : pour une même (clé, début, fin), le dépôt le plus ancien (jamais les corrections) ;
- trimestres dérivés par différence des cumuls ; 12 mois glissants = 4 trimestres consécutifs, disponibles quand le
  dernier des 4 l'est ; un annuel publié prime à sa date de fin.

Sortie : donnees/derive/sec_faits.parquet  (cik, cle, fin, valeur, disponible) — durées en trimestres (« cle »),
annuels (« cle_a ») et instants.
"""
from __future__ import annotations

import os
import zipfile

import numpy as np
import pandas as pd

from ig import chemin

FORMES = {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT", "10-KT/A", "10-QT/A"}

# clé → (liste de concepts par priorité, unité, taxonomie)
DUREES = {
    "rev": (["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
             "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "SalesRevenueServicesNet",
             "RevenuesNetOfInterestExpense",
             # 29/11/2026 (audit d'échantillon : Valero sans CA de 2010 à 2018) : CA TOTAL sous un concept sectoriel,
             # en dernière priorité ; pas les composantes (loyers, commissions) ni le CA des participations
             "RefiningAndMarketingRevenue", "OilAndGasRevenue", "RegulatedAndUnregulatedOperatingRevenue",
             "HealthCareOrganizationRevenue", "RealEstateRevenueNet", "ElectricUtilityRevenue"], "USD"),
    "gp": (["GrossProfit"], "USD"),
    "cor": (["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices"], "USD"),
    "oi": (["OperatingIncomeLoss"], "USD"),
    # 29/11/2026 (audit) : concepts de repli, toujours en dernière priorité (jamais à la place d'un concept principal)
    "ni": (["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"], "USD"),
    "cfo": (["NetCashProvidedByUsedInOperatingActivities",
             "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"], "USD"),
    "da": (["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
            "DepreciationAmortizationAndAccretionNet", "Depreciation"], "USD"),
    "capex": (["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
               "PaymentsToAcquireOtherPropertyPlantAndEquipment", "PaymentsForCapitalImprovements"], "USD"),
    "sbc": (["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"], "USD"),
    "int": (["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
             "InterestPaidNet", "InterestPaid"], "USD"),               # repli : intérêts payés (flux de trésorerie)
    "sga": (["SellingGeneralAndAdministrativeExpense", "GeneralAndAdministrativeExpense"], "USD"),  # repli : G&A seuls
    "rd": (["ResearchAndDevelopmentExpense"], "USD"),
    "adv": (["AdvertisingExpense"], "USD"),
    "nsh": (["WeightedAverageNumberOfSharesOutstandingBasic"], "shares"),
    # ajouts du 13/11/2026 (cartographie §3, §5) : qualité des bénéfices, rachats et dividendes, intrants énergétiques
    "imp": (["AssetImpairmentCharges", "GoodwillImpairmentLoss", "ImpairmentOfLongLivedAssetsHeldForUse",
             "GoodwillAndIntangibleAssetImpairment"], "USD"),
    "restr": (["RestructuringCharges", "RestructuringCosts", "RestructuringCostsAndAssetImpairmentCharges"], "USD"),
    "buyb": (["PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"], "USD"),
    "div": (["PaymentsOfDividendsCommonStock", "PaymentsOfDividends", "PaymentsOfOrdinaryDividends"], "USD"),
    "fuel": (["FuelCosts", "AircraftFuelAndRelatedTaxes", "FuelAndPurchasedPowerExpense"], "USD"),
    # ajouts du 14/11/2026 (BASES_MANQUANTES §4) : ROIC
    "tax": (["IncomeTaxExpenseBenefit"], "USD"),
    "pretax": (["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"], "USD"),
}
INSTANTS = {
    "assets": (["Assets"], "USD"),
    "liab": (["Liabilities"], "USD"),
    "lse": (["LiabilitiesAndStockholdersEquity"], "USD"),
    "eq": (["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "USD"),
    "cash": (["CashAndCashEquivalentsAtCarryingValue",
              "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash", "CashAndDueFromBanks"], "USD"),
    "dlt": (["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"], "USD"),
    "dct": (["LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"], "USD"),
    "stb": (["ShortTermBorrowings", "CommercialPaper"], "USD"),
    "ppe": (["PropertyPlantAndEquipmentNet"], "USD"),
    "defrev": (["ContractWithCustomerLiabilityCurrent", "DeferredRevenueCurrent"], "USD"),
    "sh": (["CommonStockSharesOutstanding"], "shares"),
    # ajouts du 13/11/2026 (cartographie §3, §5) : dette à refinancer, liquidité, engagements, carnet, banques
    "dette_12m": (["LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths"], "USD"),
    "dette_an2": (["LongTermDebtMaturitiesRepaymentsOfPrincipalInYearTwo"], "USD"),
    "credit_dispo": (["LineOfCreditFacilityRemainingBorrowingCapacity"], "USD"),
    "credit_max": (["LineOfCreditFacilityMaximumBorrowingCapacity"], "USD"),
    "engag_achat": (["UnrecordedUnconditionalPurchaseObligationBalanceSheetAmount", "PurchaseObligation",
                     "LongTermPurchaseCommitmentAmount"], "USD"),
    "loyers": (["OperatingLeaseLiability", "OperatingLeasesFutureMinimumPaymentsDue"], "USD"),
    # DEC-92 : engagements d'achat NON ANNULABLES par définition du concept, et échéancier total des loyers futurs
    "engag_non_annul": (["UnrecordedUnconditionalPurchaseObligationBalanceSheetAmount"], "USD"),
    "loyers_futurs": (["LesseeOperatingLeaseLiabilityPaymentsDue", "OperatingLeasesFutureMinimumPaymentsDue"], "USD"),
    "carnet": (["RevenueRemainingPerformanceObligation"], "USD"),
    "goodwill": (["Goodwill"], "USD"),
    # ajouts du 14/11/2026 (BASES_MANQUANTES §4) : besoin en fonds de roulement
    "creances": (["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"], "USD"),
    "fourn": (["AccountsPayableCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent"], "USD"),
    "stocks": (["InventoryNet"], "USD"),
    "depots": (["Deposits"], "USD"),
    "afs_pertes": (["AvailableForSaleDebtSecuritiesAccumulatedGrossUnrealizedLossBeforeTax",
                    "AvailableForSaleSecuritiesGrossUnrealizedLosses1", "AvailableForSaleSecuritiesGrossUnrealizedLoss"],
                   "USD"),
    "htm": (["HeldToMaturitySecurities", "HeldToMaturitySecuritiesAmortizedCostAfterAllowanceForCreditLoss"], "USD"),
    "htm_jv": (["HeldToMaturitySecuritiesFairValue"], "USD"),
}
DEI = {"sh_dei": (["EntityCommonStockSharesOutstanding"], "shares"),
       "float": (["EntityPublicFloat"], "USD")}

_CONCEPTS = {}
for _dico, _tax in ((DUREES, "us-gaap"), (INSTANTS, "us-gaap"), (DEI, "dei")):
    for _cle, (_lst, _u) in _dico.items():
        for _r, _c in enumerate(_lst):
            _CONCEPTS[(_tax, _c)] = (_cle, _r, _u)
INST = set(INSTANTS) | set(DEI)
TRIM = (75, 105)


MAX_DU_DEPOT = {"rev"}


def charger_repli_rev():
    """{cik: [(debut, fin, valeur, depot)]} : CA absent de companyfacts, lu dans les « Notes » SEC (plan/10 E21 ;
    scripts/rev_repli_notes/). debut au format companyfacts (jour suivant la fin de la période précédente)."""
    f = chemin("donnees", "derive", "sec_rev_repli.csv")
    if not os.path.exists(f):
        return {}
    d = pd.read_csv(f, parse_dates=["fin_trimestre", "depot"])
    out = {}
    for r in d.itertuples():
        mois = 3 if int(r.qtrs) == 1 else 12
        debut = (r.fin_trimestre - pd.DateOffset(months=mois) + pd.offsets.MonthEnd(0)) + pd.Timedelta(days=1)
        out.setdefault(int(r.cik), []).append((debut.strftime("%Y-%m-%d"), r.fin_trimestre.strftime("%Y-%m-%d"),
                                               float(r.valeur_usd), r.depot.strftime("%Y-%m-%d")))
    return out


def _faits(doc, repli=None):
    lignes = []
    facts = doc.get("facts") or {}
    for (tax, concept), (cle, rang, unite) in _CONCEPTS.items():
        bloc = (facts.get(tax) or {}).get(concept)
        if not bloc:
            continue
        for f in (bloc.get("units") or {}).get(unite, []):
            if f.get("form") not in FORMES or "filed" not in f or "end" not in f:
                continue
            lignes.append((cle, rang, f.get("start"), f["end"], float(f["val"]), f["filed"]))
    for debut, fin, val, depot in repli or ():
        # la règle « premier dépôt » fait gagner le repli quand companyfacts n'a que des valeurs plus tardives
        # (retraitées ou comparatif de l'année suivante) ; à dépôt égal, « le plus grand » (MAX_DU_DEPOT) départage :
        # le repli est la ligne TOTALE du compte de résultat, un concept companyfacts plus petit est une composante
        lignes.append(("rev", len(DUREES["rev"][0]), debut, fin, val, depot))
    if not lignes:
        return None
    df = pd.DataFrame(lignes, columns=["cle", "rang", "debut", "fin", "valeur", "filed"])
    for c in ("debut", "fin", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna(subset=["fin", "filed"])
    # chiffre d'affaires : plusieurs concepts pour la MÊME période dans le même dépôt → le plus grand (un total est ≥ ses
    # parties). Audit C du 30/11 : General Mills balise « Revenues » pour un sous-ensemble (2,19 Md$) et son CA total
    # (18,1 Md$) en RevenueFromContractWithCustomer ; le rang des concepts faisait gagner le sous-ensemble à l'annuel,
    # alors que les trimestres venaient de l'autre concept → CA 12 mois oscillant entre 18,6 et 2,1 Md$
    rev = df["cle"].isin(MAX_DU_DEPOT)
    if rev.any():
        r_ = df[rev].copy()
        r_["premier"] = r_.groupby(["cle", "debut", "fin"])["filed"].transform("min")
        r_ = r_[r_["filed"] == r_["premier"]].sort_values("valeur", ascending=False)
        r_ = r_.drop_duplicates(["cle", "debut", "fin"], keep="first").drop(columns="premier")
        df = pd.concat([df[~rev], r_], ignore_index=True)
    df = df.sort_values(["cle", "debut", "fin", "filed", "rang"]).drop_duplicates(["cle", "debut", "fin"], keep="first")
    return df


def _trimestres(df):
    sorties = []
    for cle, g in df.groupby("cle"):
        if cle in INST:
            h = g.sort_values(["fin", "filed"]).drop_duplicates("fin", keep="first")
            sorties.append(pd.DataFrame({"cle": cle, "fin": h["fin"].values, "valeur": h["valeur"].values,
                                         "disponible": h["filed"].values}))
            continue
        g = g.dropna(subset=["debut"])
        duree = (g["fin"] - g["debut"]).dt.days
        q = {}
        for r in g[(duree >= TRIM[0]) & (duree <= TRIM[1])].itertuples():
            q[r.fin] = (r.valeur, r.filed)
        if cle != "nsh":  # une moyenne pondérée ne se dérive pas par différence de cumuls
            for _, h in g.groupby("debut"):
                h = h.sort_values("fin")
                fins, vals, fil = h["fin"].tolist(), h["valeur"].tolist(), h["filed"].tolist()
                for i in range(1, len(fins)):
                    if TRIM[0] <= (fins[i] - fins[i - 1]).days <= TRIM[1]:
                        derive = (vals[i] - vals[i - 1], max(fil[i], fil[i - 1]))
                        # le trimestre connu LE PLUS TÔT : un T4 direct n'apparaît souvent que comme comparatif du dépôt
                        # de l'année suivante, alors que annuel − 9 mois est connu dès le 10-K (CA 12 mois bloqué
                        # 2 à 4 trimestres : 9 386 nœuds, 616 sociétés ; section C, 08/12/2026)
                        if fins[i] not in q or derive[1] < q[fins[i]][1]:
                            q[fins[i]] = derive
        if q:
            fins = sorted(q)
            sorties.append(pd.DataFrame({"cle": cle, "fin": fins, "valeur": [q[f][0] for f in fins],
                                         "disponible": [q[f][1] for f in fins]}))
        ann = g[(duree >= 350) & (duree <= 380)].sort_values(["fin", "filed"]).drop_duplicates("fin", keep="first")
        if len(ann):
            sorties.append(pd.DataFrame({"cle": cle + "_a", "fin": ann["fin"].values, "valeur": ann["valeur"].values,
                                         "disponible": ann["filed"].values}))
    return pd.concat(sorties, ignore_index=True) if sorties else None


def extraire(dossier_sec, ciks):
    """companyfacts.zip, restreint aux `ciks` → donnees/derive/sec_faits.parquet."""
    import orjson
    sorties = []
    repli = charger_repli_rev()
    with zipfile.ZipFile(os.path.join(dossier_sec, "companyfacts.zip")) as z:
        for nom in z.namelist():
            if not nom.startswith("CIK"):
                continue
            try:
                cik = int(nom[3:13])
            except ValueError:
                continue
            if cik not in ciks:
                continue
            df = _faits(orjson.loads(z.read(nom)), repli.get(cik))
            if df is None:
                continue
            t = _trimestres(df)
            if t is not None:
                t.insert(0, "cik", cik)
                sorties.append(t)
    out = pd.concat(sorties, ignore_index=True)
    out["fin"] = pd.to_datetime(out["fin"]).astype("datetime64[ns]")
    out["disponible"] = pd.to_datetime(out["disponible"]).astype("datetime64[ns]")
    os.makedirs(chemin("donnees", "derive"), exist_ok=True)
    out.to_parquet(chemin("donnees", "derive", "sec_faits.parquet"))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Valeurs connues à chaque fin de mois

def _ttm(q):
    """Trimestres (fin, valeur, disponible) triés → 12 mois glissants (4 trimestres consécutifs)."""
    fins = q["fin"].values.astype("datetime64[D]")
    v, d = q["valeur"].values, q["disponible"].values
    out = []
    for i in range(3, len(fins)):
        ec = np.diff(fins[i - 3:i + 1]).astype(int)
        if np.all((ec >= TRIM[0]) & (ec <= TRIM[1])):
            out.append((fins[i], v[i - 3:i + 1].sum(), d[i - 3:i + 1].max()))
    return pd.DataFrame(out, columns=["fin", "valeur", "disponible"])


class ParCle(dict):
    """Faits d'une société groupés UNE fois par clé (series_cle les filtrait ~50 fois : 20 % de la reconstruction,
    profil du 09/12/2026). Même contenu que faits_cik[faits_cik["cle"] == cle], ordre des lignes conservé."""
    def __init__(self, faits_cik):
        super().__init__((k, g) for k, g in faits_cik.groupby("cle", sort=False))
        self.vide = faits_cik.iloc[:0]

    def __getitem__(self, cle):
        return dict.get(self, cle, self.vide)


def _sel(faits_cik, cle):
    return faits_cik[cle] if isinstance(faits_cik, ParCle) else faits_cik[faits_cik["cle"] == cle]


def series_cle(faits_cik, cle):
    """Série (fin, valeur, disponible) d'une clé : TTM pour une durée (annuel publié prioritaire), instant sinon.
    faits_cik : DataFrame des faits d'une société, ou ParCle(faits) (plus rapide quand on lit beaucoup de clés)."""
    if cle in INST:
        s = _sel(faits_cik, cle)[["fin", "valeur", "disponible"]]
        return s.sort_values("fin").reset_index(drop=True)
    q = _sel(faits_cik, cle).sort_values("fin")[["fin", "valeur", "disponible"]].reset_index(drop=True)
    if cle == "nsh":
        return q
    t = _ttm(q) if len(q) >= 4 else pd.DataFrame(columns=["fin", "valeur", "disponible"])
    a = _sel(faits_cik, cle + "_a")[["fin", "valeur", "disponible"]]
    if len(a) and len(t):
        # annuel publié et somme des 4 trimestres incohérents (× 2 ou signes opposés) : concepts différents mélangés
        # (audit C du 30/11 : Emerson 2022 CA annuel 1,66 Md$ pour 18,5 ; Intel D&A 2017 ; Ventas capex ; 173 cas,
        # 0,15 %). CA : le plus grand (un total ≥ ses parties) ; autres clés : période retirée (vide plutôt que faux,
        # la dernière valeur cohérente reste en vigueur)
        m = a.merge(t, on="fin", suffixes=("_a", "_q"))
        va, vq = m["valeur_a"].astype(float), m["valeur_q"].astype(float)
        grand = np.maximum(va.abs(), vq.abs()) > 1e7
        conflit = grand & ((va * vq < 0) | (np.maximum(va.abs(), vq.abs()) > 2 * np.minimum(va.abs(), vq.abs())))
        fins_c = set(m.loc[conflit, "fin"])
        if fins_c:
            if cle in MAX_DU_DEPOT:
                garder_q = set(m.loc[conflit & (vq.abs() > va.abs()), "fin"])
                a = a[~a["fin"].isin(garder_q)]
                t = t[~t["fin"].isin(fins_c - garder_q)]
            else:
                # les trimestres peuvent être eux-mêmes le concept partiel (Intel D&A 2017 : 3,3 Md$ sur 12 mois pour
                # plus de 7) : sommes de 4 trimestres retirées sur l'année qui entoure le conflit ; reste l'annuel
                # cohérent le plus récent
                a = a[~a["fin"].isin(fins_c)]
                tf = pd.to_datetime(t["fin"])
                hors = np.ones(len(t), bool)
                for fc in fins_c:
                    fc = pd.Timestamp(fc)
                    hors &= ~((tf > fc - pd.Timedelta(days=365)) & (tf < fc + pd.Timedelta(days=270))).values
                t = t[hors]
    if len(a):
        t = pd.concat([a, t]).drop_duplicates("fin", keep="first")
    t = t.sort_values("fin").reset_index(drop=True)
    for c in ("fin", "disponible"):
        t[c] = pd.to_datetime(t[c]).astype("datetime64[ns]")
    return t


def connue_a(serie, dates, decalage_an=False, avec_depot=False):
    """Pour chaque date de décision : valeur de la période la plus récente déjà publiée (disponible < date).

    decalage_an : valeur de la période un an avant celle-ci (pour les croissances), ± 25 jours.
    Renvoie (valeurs, fins) alignées sur `dates` ; avec avec_depot=True, aussi la date de dépôt de chaque valeur
    (utile pour les nombres d'actions : un dépôt postérieur à un split présente des chiffres déjà ajustés)."""
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    if serie is None or not len(serie):
        vide = (np.full(n, np.nan), np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]"))
        return vide + (np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]"),) if avec_depot else vide
    s = serie.sort_values("disponible").reset_index(drop=True)
    depots = s["disponible"].values.astype("datetime64[ns]")
    d_out = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    fins = s["fin"].values.astype("datetime64[ns]")
    # période la plus récente parmi celles déjà publiées (une correction tardive d'une vieille période ne recule pas)
    best = np.maximum.accumulate(fins.astype("int64"))
    idx_best = np.array([np.where(fins.astype("int64") == b)[0][0] for b in best]) if len(best) else best
    pos = np.searchsorted(s["disponible"].values.astype("datetime64[ns]"), dates.values, side="left") - 1
    vals = np.full(n, np.nan)
    f_out = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    for k, p in enumerate(pos):
        if p < 0:
            continue
        j = idx_best[p]
        f = fins[j]
        if decalage_an:
            cible = f - np.timedelta64(365, "D")
            ff = fins[:p + 1]
            ok = np.abs((ff - cible).astype("timedelta64[D]").astype(int)) <= 25
            if not ok.any():
                continue
            jj = np.where(ok)[0][-1]
            vals[k] = s["valeur"].values[jj]
            f_out[k] = ff[jj]
            d_out[k] = depots[jj]
        else:
            vals[k] = s["valeur"].values[j]
            f_out[k] = f
            d_out[k] = depots[j]
    return (vals, f_out, d_out) if avec_depot else (vals, f_out)


def trimestre_yoy(faits_cik, cle, dates):
    """Croissance sur un an du dernier trimestre publié et du précédent : (g_q, g_{q−1}) à chaque date."""
    q = _sel(faits_cik, cle).sort_values("fin")[["fin", "valeur", "disponible"]].reset_index(drop=True)
    n = len(dates)
    if len(q) < 6:
        return np.full(n, np.nan), np.full(n, np.nan)
    fins = q["fin"].values.astype("datetime64[D]")
    v = q["valeur"].values
    g = np.full(len(q), np.nan)
    for i in range(len(q)):
        cible = fins[i] - np.timedelta64(365, "D")
        j = np.where(np.abs((fins[:i] - cible).astype(int)) <= 25)[0]
        if len(j) and v[j[-1]] > 0:
            g[i] = v[i] / v[j[-1]] - 1.0
    disp = q["disponible"].values.astype("datetime64[ns]")
    gq, gp = np.full(n, np.nan), np.full(n, np.nan)
    for k, d in enumerate(pd.DatetimeIndex(dates).values):
        ok = np.where(disp < d)[0]
        if len(ok) < 2:
            continue
        ordre = ok[np.argsort(fins[ok])]
        gq[k], gp[k] = g[ordre[-1]], g[ordre[-2]]
    return gq, gp
