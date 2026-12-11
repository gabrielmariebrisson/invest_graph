"""Entité à plusieurs CIK (ancien CIK + holding) : inities, age_wikidata (ig/donnees/en_main.py) et
plus._serie_par_entite ne doivent pas laisser le dernier CIK écraser les autres (correction du 08/12/2026)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RACINE)

from ig.donnees import en_main, plus  # noqa: E402

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

DATES = pd.date_range("2011-01-01", "2020-12-01", freq="MS")
M = len(DATES)


def _idx(s):
    return list(DATES).index(pd.Timestamp(s))


def _redirige(monkeypatch, tmp_path, tr, ro):
    d = tmp_path / "derive"
    d.mkdir(exist_ok=True)
    tr.to_parquet(d / "insiders_transactions.parquet")
    ro.to_parquet(d / "insiders_roles.parquet")
    monkeypatch.setattr(en_main, "chemin", lambda *a: str(tmp_path.joinpath(*a[1:])) if a[0] == "donnees"
                        and a[1] == "derive" else str(tmp_path.joinpath(*a)))


def _tr(lignes):
    return pd.DataFrame(lignes, columns=["cik_emetteur", "depot", "code", "valeur", "cik_personnes"]).assign(
        depot=lambda d: pd.to_datetime(d["depot"]))


def _ro(lignes):
    return pd.DataFrame(lignes, columns=["cik_emetteur", "depot"]).assign(depot=lambda d: pd.to_datetime(d["depot"]))


TR = _tr([(111, "2012-03-10", "P", 100.0, [1, 2]), (111, "2012-03-11", "S", 40.0, [3]),
          (222, "2019-03-10", "P", 500.0, [4])])
RO = _ro([(111, "2010-06-01"), (222, "2018-01-01")])


def test_inities_ancien_puis_holding(monkeypatch, tmp_path):
    _redirige(monkeypatch, tmp_path, TR, RO)
    cap = np.full((M, 1), 1000.0)
    out = en_main.inities({111: [0], 222: [0]}, DATES, M, 1, cap)
    a, v, n = out["achats_inities_6m"][:, 0], out["ventes_inities_6m"][:, 0], out["acheteurs_inities_6m"][:, 0]
    assert a[_idx("2012-05-01")] == pytest.approx(0.1)       # achats de 111 comptés en 2012
    assert v[_idx("2012-05-01")] == pytest.approx(0.04)
    assert n[_idx("2012-05-01")] == 2
    assert a[_idx("2019-05-01")] == pytest.approx(0.5)       # ceux de 222 en 2019
    assert n[_idx("2019-05-01")] == 1
    assert a[_idx("2015-01-01")] == 0.0                      # pas d'écrasement par NaN : couvert, sans achat
    assert not np.isnan(a[_idx("2011-01-01"):]).any()


def test_inities_couvert_des_plus_ancien_depot(monkeypatch, tmp_path):
    _redirige(monkeypatch, tmp_path, TR, RO)
    out = en_main.inities({111: [0], 222: [0]}, DATES, M, 1, np.full((M, 1), 1000.0))
    a = out["achats_inities_6m"][:, 0]
    assert not np.isnan(a[_idx("2011-01-01")])   # couvert depuis 2010-06 (avant la grille)
    # avec un ancien CIK dont le premier dépôt est dans la grille, NaN avant, couvert après
    ro = _ro([(111, "2013-06-01"), (222, "2018-01-01")])
    _redirige(monkeypatch, tmp_path, TR.iloc[:0], ro)
    a = en_main.inities({111: [0], 222: [0]}, DATES, M, 1, np.full((M, 1), 1000.0))["achats_inities_6m"][:, 0]
    assert np.isnan(a[_idx("2013-06-01")])                   # dd > d0 strict
    assert np.isnan(a[_idx("2012-01-01")])
    assert a[_idx("2013-07-01")] == 0.0
    assert a[_idx("2016-01-01")] == 0.0                      # le CIK 222 (dépôt 2018) n'efface pas la couverture


def test_inities_un_seul_cik(monkeypatch, tmp_path):
    _redirige(monkeypatch, tmp_path, TR, RO)
    out = en_main.inities({111: [0], 999: [1]}, DATES, M, 2, np.full((M, 2), 1000.0))
    a = out["achats_inities_6m"]
    assert a[_idx("2012-05-01"), 0] == pytest.approx(0.1)
    assert a[_idx("2019-05-01"), 0] == 0.0                   # les achats de 222 ne sont pas à l'entité 0
    assert np.isnan(a[:, 1]).all()                           # CIK sans formulaire connu : NaN


def test_inities_cik_absent_et_fichier_vide(monkeypatch, tmp_path):
    _redirige(monkeypatch, tmp_path, TR, RO)
    out = en_main.inities({}, DATES, M, 1, np.full((M, 1), 1000.0))
    assert np.isnan(out["achats_inities_6m"]).all()
    # capitalisation nulle -> NaN, pas de division par zéro
    out = en_main.inities({111: [0]}, DATES, M, 1, np.zeros((M, 1)))
    assert np.isnan(out["achats_inities_6m"]).all()


def _wiki(monkeypatch, tmp_path, lignes):
    d = tmp_path / "donnees" / "brut" / "wikidata"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes, columns=["cik", "fondation"]).to_csv(d / "cik_fondation.csv", index=False)
    monkeypatch.setattr(en_main, "chemin", lambda *a: str(tmp_path.joinpath(*a)))


def test_age_wikidata_plus_ancien_cik(monkeypatch, tmp_path):
    _wiki(monkeypatch, tmp_path, [("111", "1950-01-01T00:00:00Z"), ("222", "2015-05-05T00:00:00Z")])
    for cik_ent in ({111: [0], 222: [0]}, {222: [0], 111: [0]}):     # indépendant de l'ordre
        out = en_main.age_wikidata(cik_ent, DATES, M, 1)
        assert out[_idx("2012-01-01"), 0] == 62
        assert out[_idx("2020-12-01"), 0] == 70


def test_age_wikidata_cas_simples_et_limites(monkeypatch, tmp_path):
    _wiki(monkeypatch, tmp_path, [("222", "2015-05-05T00:00:00Z"), ("333", "abc"), ("444", "1500-01-01")])
    out = en_main.age_wikidata({222: [0], 333: [1], 444: [2], 555: [3]}, DATES, M, 4)
    assert np.isnan(out[_idx("2012-01-01"), 0])              # âge négatif -> NaN
    assert out[_idx("2018-01-01"), 0] == 3
    assert np.isnan(out[:, 1:]).all()                        # date illisible, année < 1600, CIK absent
    # fichier absent
    monkeypatch.setattr(en_main, "chemin", lambda *a: str(tmp_path / "nul" / "x.csv"))
    assert np.isnan(en_main.age_wikidata({222: [0]}, DATES, M, 1)).all()


LIGNES = [(111, "2012-06-15", 1.0), (111, "2013-06-15", 2.0), (222, "2018-06-15", 10.0), (222, "2019-06-15", np.nan)]


def _df():
    return pd.DataFrame(LIGNES, columns=["cik", "accepted", "v"]).assign(accepted=lambda d: pd.to_datetime(d["accepted"]))


def test_serie_par_entite_multi_cik():
    out = plus._serie_par_entite(_df(), "v", {111: [0], 222: [0]}, DATES, M, 1, validite_mois=12)
    assert out[_idx("2013-01-01"), 0] == 1.0
    assert out[_idx("2013-09-01"), 0] == 2.0
    assert out[_idx("2018-09-01"), 0] == 10.0
    assert out[_idx("2019-03-01"), 0] == 10.0                # 9 mois < 12 ; dépôt NaN de 2019-06 ignoré


def test_serie_par_entite_validite_et_equivalence():
    v = 6
    out = plus._serie_par_entite(_df(), "v", {111: [0], 222: [0]}, DATES, M, 1, validite_mois=v)
    assert np.isnan(out[_idx("2014-01-01"), 0])              # 2013-06-15 + 6 mois dépassé
    assert out[_idx("2013-10-01"), 0] == 2.0
    ref = en_main._par_depot(_df(), "v", {111: [0], 222: [0]}, DATES, M, 1, validite=int(v * 30.44))
    np.testing.assert_array_equal(out, ref)


def test_serie_par_entite_un_cik_et_vide():
    out = plus._serie_par_entite(_df(), "v", {111: [0], 999: [1]}, DATES, M, 2, validite_mois=18)
    assert out[_idx("2012-09-01"), 0] == 1.0
    assert np.isnan(out[_idx("2019-01-01"), 0])
    assert np.isnan(out[:, 1]).all()
    assert np.isnan(plus._serie_par_entite(_df().iloc[:0], "v", {111: [0]}, DATES, M, 1)).all()
