"""cours_kaggle.corriger_ajustement_wiki : correction des jours de distribution exceptionnelle (CVC 2011-07-01)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
from cours_kaggle import corriger_ajustement_wiki  # noqa: E402


def _df(close, adj, dv=None, sp=None, adj_open=None):
    n = len(close)
    return pd.DataFrame({
        "date": pd.date_range("2011-06-28", periods=n, freq="D"),
        "adj_open": adj if adj_open is None else adj_open,
        "adj_close": adj, "close": close,
        "dv": dv if dv is not None else [0.0] * n,
        "sp": sp if sp is not None else [1.0] * n,
        "adj_volume": [1000.0] * n})


def test_cas_cvc():
    close = [35.76, 36.21, 25.96, 26.37]
    adj = [20.0, 20.25, 28.35, 28.80]  # +40 % le 3e jour
    g = _df(close, adj, dv=[0, 0, 10.875, 0])
    o = corriger_ajustement_wiki(g)
    r = o["adj_close"].pct_change()
    assert abs(r.iloc[2] - ((25.96 + 10.875) / 36.21 - 1)) < 1e-9
    assert o["adj_close"].iloc[-1] == adj[-1]
    assert o["corrige"].tolist() == [False, False, True, False]
    assert not o["adj_open"].isna().any()


def test_dividende_coherent_inchange():
    close = [100.0, 101.0, 99.0, 100.0]
    adj = [50.0, 50.5, 50.5 * (99 + 1) / 101, 50.5 * (99 + 1) / 101 * 100 / 99]
    g = _df(close, adj, dv=[0, 0, 1.0, 0])
    o = corriger_ajustement_wiki(g)
    assert not o["corrige"].any()
    np.testing.assert_array_equal(o["adj_close"].values, g["adj_close"].values)


def test_split_non_signale_sans_dividende_inchange():
    g = _df([100.0, 101.0, 50.5, 51.0], [50.0, 50.5, 50.5, 51.0])
    o = corriger_ajustement_wiki(g)
    assert not o["corrige"].any()
    np.testing.assert_array_equal(o["adj_close"].values, g["adj_close"].values)


def test_dividende_et_split_non_corrige():
    g = _df([100.0, 101.0, 25.0, 25.5], [20.0, 20.2, 28.0, 28.5], dv=[0, 0, 1.0, 0], sp=[1, 1, 2.0, 1])
    o = corriger_ajustement_wiki(g)
    assert not o["corrige"].any()
    np.testing.assert_array_equal(o["adj_close"].values, g["adj_close"].values)


def test_adj_open_nan_remplace():
    g = _df([10.0, 10.5, 11.0], [5.0, 5.2, 5.5], adj_open=[np.nan, 5.1, np.nan])
    o = corriger_ajustement_wiki(g)
    assert not o["adj_open"].isna().any()
    assert o["adj_open"].iloc[0] == 5.0 and o["adj_open"].iloc[2] == 5.5
    assert o["adj_open"].iloc[1] == 5.1
