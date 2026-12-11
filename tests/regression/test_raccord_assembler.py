"""Raccord entre sources dans cours_kaggle.assembler : le rendement du premier jour ajouté doit être celui de la
source ajoutée (pas un saut dû à la dérive du rapport de dividendes entre deux sources)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
from cours_kaggle import assembler  # noqa: E402


def _seg(dates, c):
    c = np.asarray(c, float)
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "o": c * 0.99, "c": c})


def _rend(df):
    s = df.set_index("date")["c"].sort_index()
    return s.pct_change()


def test_extension_vers_l_avenir_rapport_derivant():
    n, k = 30, 3
    dates = pd.bdate_range("2017-09-01", periods=n + k)
    cb = 100 * 1.001 ** np.arange(n + k)                     # vraie dynamique de B
    fac = np.concatenate([np.linspace(1.0, 1.2, n), np.full(k, 1.2)])   # A = B / fac ... dérive
    a = _seg(dates[:n], (cb / fac)[:n])
    b = _seg(dates, cb)
    r = _rend(assembler([a, b]))
    attendu = cb[n] / cb[n - 1] - 1
    assert abs(r.loc[dates[n]] - attendu) < 1e-9


def test_extension_vers_le_passe_rapport_derivant():
    n, k = 30, 3
    dates = pd.bdate_range("2017-09-01", periods=n + k)
    cb = 100 * 1.001 ** np.arange(n + k)
    fac = np.linspace(1.2, 1.0, n + k)                        # dérive
    a = _seg(dates[k:], (cb / fac)[k:])                       # A commence k jours après B
    b = _seg(dates, cb)
    r = _rend(assembler([a, b]))
    attendu = cb[k] / cb[k - 1] - 1                           # rendement B au raccord
    assert abs(r.loc[dates[k]] - attendu) < 1e-9


def test_rapport_constant_inchange():
    n, k = 20, 4
    dates = pd.bdate_range("2015-01-01", periods=n + k)
    cb = 50 * 1.002 ** np.arange(n + k)
    a = _seg(dates[:n], cb[:n] / 1.1)
    b = _seg(dates, cb)
    out = assembler([a, b]).set_index("date")["c"]
    assert len(out) == n + k
    assert np.allclose(out.values, cb / 1.1, rtol=1e-12)


def test_sans_nouvelle_date_ou_sans_jour_commun():
    d = pd.bdate_range("2015-01-01", periods=5)
    a = _seg(d, [1, 2, 3, 4, 5])
    assert len(assembler([a, a.copy()])) == 5
    b = _seg(pd.bdate_range("2016-01-01", periods=3), [9, 9, 9])
    assert len(assembler([a, b])) == 5                         # pas de chaînage à l'aveugle
