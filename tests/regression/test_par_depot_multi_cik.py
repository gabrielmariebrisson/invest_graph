"""_par_depot (ig/donnees/en_main.py) : une entité à plusieurs CIK (ancien + holding) ne doit pas être écrasée par le
dernier CIK groupé ; à chaque date, dernière valeur déposée strictement avant la décision parmi TOUS ses CIK."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RACINE)

from ig.donnees.en_main import _par_depot  # noqa: E402

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

DATES = pd.date_range("2012-01-01", "2019-12-01", freq="MS")
VALIDITE = 500


def _df(lignes):
    return pd.DataFrame(lignes, columns=["cik", "accepted", "v"]).assign(
        accepted=lambda d: pd.to_datetime(d["accepted"]))


def _attendu(lignes, ciks, validite=VALIDITE):
    """Référence naïve : dernier dépôt strictement avant la date, parmi les CIK donnés, valable `validite` jours."""
    res = []
    for d in DATES:
        c = [(pd.Timestamp(a), v) for k, a, v in lignes if k in ciks and pd.Timestamp(a) < d]
        if not c:
            res.append(np.nan)
            continue
        a, v = max(c, key=lambda x: x[0])
        res.append(v if (d - a) <= pd.Timedelta(days=validite) else np.nan)
    return np.array(res)


def _appel(lignes, cik_ent, N):
    return _par_depot(_df(lignes), "v", cik_ent, DATES, len(DATES), N, validite=VALIDITE)


ANCIEN_NOUVEAU = [(111, "2012-06-15", 1.0), (111, "2013-06-15", 2.0), (111, "2014-06-15", 3.0),
                  (111, "2015-06-15", 4.0), (222, "2018-06-15", 10.0), (222, "2019-06-15", 11.0)]


def test_ancien_puis_nouveau_cik():
    out = _appel(ANCIEN_NOUVEAU, {111: [0], 222: [0]}, 1)
    i13 = list(DATES).index(pd.Timestamp("2013-09-01"))
    i19 = list(DATES).index(pd.Timestamp("2019-09-01"))
    assert out[i13, 0] == 2.0
    assert out[i19, 0] == 11.0
    np.testing.assert_array_equal(out[:, 0], _attendu(ANCIEN_NOUVEAU, {111, 222}))


def test_depots_entrelaces():
    L = [(111, "2012-03-10", 1.0), (222, "2012-06-10", 5.0), (111, "2012-09-10", 2.0), (222, "2013-01-10", 6.0)]
    out = _appel(L, {111: [0], 222: [0]}, 1)
    np.testing.assert_array_equal(out[:, 0], _attendu(L, {111, 222}))
    assert out[list(DATES).index(pd.Timestamp("2012-07-01")), 0] == 5.0
    assert out[list(DATES).index(pd.Timestamp("2012-10-01")), 0] == 2.0


def test_trou_superieur_a_validite_donne_nan():
    out = _appel(ANCIEN_NOUVEAU, {111: [0], 222: [0]}, 1)
    assert np.isnan(out[list(DATES).index(pd.Timestamp("2017-06-01")), 0])


def test_un_seul_cik_inchange():
    L = [(111, a, v) for k, a, v in ANCIEN_NOUVEAU if k == 111]
    out = _appel(L, {111: [0]}, 1)
    np.testing.assert_array_equal(out[:, 0], _attendu(L, {111}))


def test_deux_entites_distinctes_independantes():
    L = [(111, "2012-06-15", 1.0), (222, "2012-08-15", 7.0)]
    out = _appel(L, {111: [0], 222: [1]}, 2)
    np.testing.assert_array_equal(out[:, 0], _attendu(L, {111}))
    np.testing.assert_array_equal(out[:, 1], _attendu(L, {222}))


def test_cik_partage_remplit_les_deux_entites():
    L = [(111, "2012-06-15", 1.0), (111, "2013-06-15", 2.0)]
    out = _appel(L, {111: [0, 1]}, 2)
    np.testing.assert_array_equal(out[:, 0], out[:, 1])
    np.testing.assert_array_equal(out[:, 0], _attendu(L, {111}))


def test_df_vide_et_nan_ignores():
    out = _appel([(111, "2012-06-15", np.nan)], {111: [0]}, 1)
    assert np.isnan(out).all()
