"""_trimestres (ig/donnees/sec.py) : le trimestre dérivé (cumul - cumul précédent) publié plus tôt l'emporte sur le
fait direct de 3 mois qui n'apparaît que comme comparatif tardif (AA T4-2009 déposé en 2011-02)."""
import os
import sys

import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RACINE)

from ig.donnees import sec  # noqa: E402

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

T = pd.Timestamp


def _df(lignes, cle="rev"):
    df = pd.DataFrame([(cle, 0, d, f, v, dep) for d, f, v, dep in lignes],
                      columns=["cle", "rang", "debut", "fin", "valeur", "filed"])
    for c in ("debut", "fin", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


BASE = [  # T1, T2, T3 directs à temps ; cumul 9 mois ; annuel
    ("2009-01-01", "2009-03-31", 90.0, "2009-05-01"),
    ("2009-04-01", "2009-06-30", 100.0, "2009-08-01"),
    ("2009-07-01", "2009-09-30", 110.0, "2009-10-30"),
    ("2009-01-01", "2009-09-30", 300.0, "2009-10-30"),
    ("2009-01-01", "2009-12-31", 400.0, "2010-02-20"),
]


def _ligne(df, cle, fin):
    t = sec._trimestres(df)
    return t[(t["cle"] == cle) & (t["fin"] == T(fin))].iloc[0]


def test_t4_direct_tardif_remplace_par_derive():
    df = _df(BASE + [("2009-10-01", "2009-12-31", 100.0, "2011-02-15")])
    r = _ligne(df, "rev", "2009-12-31")
    assert r["disponible"] == T("2010-02-20")
    assert r["valeur"] == 100.0


def test_direct_depose_avant_derive_reste():
    df = _df(BASE + [("2009-10-01", "2009-12-31", 101.0, "2010-02-10")])
    r = _ligne(df, "rev", "2009-12-31")
    assert r["disponible"] == T("2010-02-10")
    assert r["valeur"] == 101.0


def test_trimestre_sans_derive_garde_direct():
    df = _df(BASE + [("2009-10-01", "2009-12-31", 100.0, "2011-02-15")])
    r = _ligne(df, "rev", "2009-03-31")  # pas de cumul précédent : aucun dérivé possible
    assert r["valeur"] == 90.0 and r["disponible"] == T("2009-05-01")


def test_direct_seul_sans_cumuls_reste():
    df = _df([("2009-10-01", "2009-12-31", 100.0, "2011-02-15")])
    r = _ligne(df, "rev", "2009-12-31")
    assert r["valeur"] == 100.0 and r["disponible"] == T("2011-02-15")


def test_nsh_jamais_derive():
    lignes = [(d, f, v, dep) for d, f, v, dep in BASE] + [("2009-10-01", "2009-12-31", 100.0, "2011-02-15")]
    r = _ligne(_df(lignes, cle="nsh"), "nsh", "2009-12-31")
    assert r["disponible"] == T("2011-02-15") and r["valeur"] == 100.0


def test_cas_limite_valeurs_nan_dates_absentes():
    df = _df(BASE + [("2009-10-01", "2009-12-31", 100.0, "2011-02-15")])
    df.loc[0, "debut"] = pd.NaT  # début absent : ligne ignorée, pas d'exception
    t = sec._trimestres(df)
    assert (t["cle"] == "rev").any()
