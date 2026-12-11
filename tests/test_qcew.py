"""Tests de sic_vers_naics et qcew (ig/donnees/en_main.py) : concordance SIC -> NAICS, absence de fuite du futur
(publication au 1er décembre N+1), repli 3 chiffres -> 2 chiffres, trous d'années, pression salariale."""
import numpy as np
import pandas as pd
import pytest

from ig.donnees import en_main


@pytest.mark.parametrize("sic,attendu", [
    (2834, ("325", "31-33")), (3571, ("334", "31-33")), (3841, ("339", "31-33")),
    (7372, (None, "51")), (7370, (None, "54")), (4911, (None, "22")),
    (5812, (None, "72")), (6798, (None, "53")), (6020, (None, "52")),
])
def test_sic_vers_naics(sic, attendu):
    assert en_main.sic_vers_naics(sic) == attendu


@pytest.mark.parametrize("sic", [np.nan, 0, None])
def test_sic_vers_naics_invalide(sic):
    assert en_main.sic_vers_naics(sic) is None


def _ligne(annee, naics, sal, emp=100.0, niveau=3):
    return dict(annee=annee, naics=naics, niveau=niveau, emploi=emp, salaire_moyen=sal,
                publication=pd.Timestamp(f"{annee + 1}-12-01"))


@pytest.fixture
def fabrique(tmp_path, monkeypatch):
    def f(lignes):
        p = tmp_path / "qcew_secteurs.parquet"
        pd.DataFrame(lignes).to_parquet(p)
        vrai = en_main.chemin
        monkeypatch.setattr(en_main, "chemin",
                            lambda *a: str(p) if a == ("donnees", "derive", "qcew_secteurs.parquet") else vrai(*a))
    return f


def _appel(sic, dates, eff=1.0):
    sic_v = np.array([[float(sic)]] * len(dates))
    e = np.full((len(dates), 1), eff)
    return en_main.qcew(sic_v, e, pd.DatetimeIndex(dates), len(dates), 1)


def _serie(naics, sals, debut=2013, niveau=3):
    return [_ligne(debut + k, naics, s, niveau=niveau) for k, s in enumerate(sals)]


def test_pas_de_fuite_du_futur(fabrique):
    fabrique(_serie("325", [100.0, 110.0, 130.0, 200.0]))  # 2013..2016
    r = _appel(2834, ["2016-11-30", "2016-12-31"])["qcew_croissance_salaire"]
    assert r[0, 0] == pytest.approx(np.log(110 / 100))   # année 2014 (publiée 2015-12-01), pas 2015
    assert r[1, 0] == pytest.approx(np.log(130 / 110))   # année 2015 (publiée 2016-12-01)


def test_avant_toute_publication(fabrique):
    fabrique(_serie("325", [100.0, 110.0]))
    r = _appel(2834, ["2013-06-30"])
    assert np.isnan(r["qcew_croissance_salaire"]).all()


def test_croissance_emploi(fabrique):
    l = [_ligne(2013, "325", 100.0, emp=1000.0), _ligne(2014, "325", 100.0, emp=1100.0)]
    fabrique(l)
    r = _appel(2834, ["2016-01-31"])
    assert r["qcew_croissance_emploi"][0, 0] == pytest.approx(np.log(1.1))


def test_sous_secteur_prioritaire(fabrique):
    fabrique(_serie("325", [100.0, 110.0]) + _serie("31-33", [100.0, 150.0], niveau=2))
    r = _appel(2834, ["2016-01-31"])["qcew_croissance_salaire"]
    assert r[0, 0] == pytest.approx(np.log(1.1))


def test_repli_secteur_2_chiffres(fabrique):
    fabrique(_serie("334", [100.0, 110.0]) + _serie("31-33", [100.0, 150.0], niveau=2))
    r = _appel(2834, ["2016-01-31"])["qcew_croissance_salaire"]  # 325 absent -> 31-33
    assert r[0, 0] == pytest.approx(np.log(1.5))


def test_secteur_sans_3_chiffres_utilise_2_chiffres(fabrique):
    fabrique(_serie("51", [100.0, 120.0], niveau=2))
    assert _appel(7372, ["2016-01-31"])["qcew_croissance_salaire"][0, 0] == pytest.approx(np.log(1.2))


def test_sic_non_rattache_nan(fabrique):
    fabrique(_serie("325", [100.0, 110.0]))
    assert np.isnan(_appel(9999, ["2016-01-31"])["qcew_croissance_salaire"]).all()
    assert np.isnan(_appel(np.nan, ["2016-01-31"])["qcew_croissance_salaire"]).all()


def test_trou_d_annee_pas_de_croissance(fabrique):
    fabrique([_ligne(2012, "325", 100.0), _ligne(2014, "325", 120.0)])  # 2013 manque
    r = _appel(2834, ["2016-01-31"])["qcew_croissance_salaire"]  # année connue 2014, précédente 2012
    assert np.isnan(r[0, 0])


def test_pression_salariale(fabrique):
    fabrique(_serie("325", [100.0, 110.0]))
    r = _appel(2834, ["2016-01-31"], eff=3.0)
    assert r["qcew_pression_salariale"][0, 0] == pytest.approx(3.0 * np.log(1.1))


def test_pression_nan_si_effectifs_nan(fabrique):
    fabrique(_serie("325", [100.0, 110.0]))
    r = _appel(2834, ["2016-01-31"], eff=np.nan)
    assert np.isfinite(r["qcew_croissance_salaire"][0, 0])
    assert np.isnan(r["qcew_pression_salariale"][0, 0])


def test_fichier_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(en_main, "chemin", lambda *a: str(tmp_path / "absent.parquet"))
    r = _appel(2834, ["2016-01-31"])
    assert all(np.isnan(v).all() for v in r.values())
