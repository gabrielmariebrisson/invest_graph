"""Règles cas par cas de la concentration des clients et des ventes à l'État (DEC-73)."""
import pandas as pd
import pytest

from ig.donnees import plus


def _faits(lignes):
    d = pd.DataFrame(lignes, columns=["adsh", "tag", "value", "segments"])
    d["cik"] = 1
    d["accepted"] = pd.Timestamp("2015-02-13")
    d["ddate"] = "20141231"
    d["qtrs"] = "4"
    d["uom"] = "pure"
    d["axe"] = ""
    d["membre"] = ""
    return d


@pytest.fixture(autouse=True)
def periode():
    plus._FIN_DEPOT.clear()
    plus._FIN_DEPOT.update({"a": "20141231"})
    yield
    plus._FIN_DEPOT.clear()


def test_intel_agregat_sans_nom_ecarte():
    b = "ConcentrationRiskByBenchmark=SalesRevenueNet;ConcentrationRiskByType=CustomerConcentrationRisk;"
    d = _faits([("a", "ConcentrationRiskPercentage1", 0.18, b + "MajorCustomers=HewlettPackardCompany;"),
                ("a", "ConcentrationRiskPercentage1", 0.14, b + "MajorCustomers=DellInc;"),
                ("a", "ConcentrationRiskPercentage1", 0.44, b)])
    assert plus.concentration_par_depot(d)["value"].tolist() == [0.18]


def test_membres_agreges_et_types_non_client():
    b = "ConcentrationRiskByBenchmark=SalesRevenueNet;ConcentrationRiskByType="
    d = _faits([("a", "ConcentrationRiskPercentage1", 0.9, b + "CustomerConcentrationRisk;MajorCustomers=TopTenCustomers;"),
                ("a", "ConcentrationRiskPercentage1", 0.95, b + "GeographicConcentrationRiskCustomersHeadquarters;"),
                ("a", "ConcentrationRiskPercentage1", 1.0, b + "ProductConcentrationRisk;"),
                ("a", "ConcentrationRiskPercentage1", 0.12, b + "CustomerConcentrationRisk;MajorCustomers=Walmart;")])
    assert plus.concentration_par_depot(d)["value"].tolist() == [0.12]


def test_comparatif_annee_precedente_ignore():
    b = "ConcentrationRiskByBenchmark=SalesRevenueNet;ConcentrationRiskByType=CustomerConcentrationRisk;"
    d = _faits([("a", "ConcentrationRiskPercentage1", 0.43, b + "MajorCustomers=USGovernment;")])
    d["ddate"] = "20131231"
    assert plus.concentration_par_depot(d).empty


def test_total_etat_parties():
    # total publié
    assert plus._total_etat({"USGovernment": 0.73, "ForeignMilitarySalesThroughUSGovernment": 0.2})[0] == 0.73
    # Leidos : DoD + autres agences, sans total
    s, m = plus._total_etat({"USDoDAndUSIntelligenceCommunity": 8.4, "OtherGovernmentAgencies": 6.5})
    assert (s, m) == (pytest.approx(14.9), 8.4)
    # Lockheed : hors FMS + FMS
    s, _ = plus._total_etat({"UsGovernmentSalesExcludingForeignMilitarySales": 0.6,
                             "ForeignMilitarySalesthroughUSGovernment": 0.13})
    assert s == pytest.approx(0.73)
    # CSRA : parties emboîtées, la somme dépasse 100 % → plus grande partie
    assert plus._choisir(plus._total_etat({"DepartmentsandAgenciesOfUSGovernment": 0.91,
                                           "DepartmentofDefense": 0.51}), 1.0) == 0.91


def test_etat_etranger_et_titres_exclus():
    for m in ("ForeignGovernmentDirectCommercialSales", "StateAndLocalGovernment", "GovernmentalAndAcademicCustomers",
              "FederalNationalMortgageAssociationCertificatesAndObligationsFNMA"):
        assert plus.ETRANGER.search(m), m
    assert not plus.ETRANGER.search("ForeignMilitarySalesThroughTheUSGovernment")
    assert not plus.ETRANGER.search("USGovernment")
