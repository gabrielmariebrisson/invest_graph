"""VTNIC (28/11/2026) : lecture orientée (gvkey1 en amont de gvkey2), lignes « soi-même » retirées, CIK voulus seuls."""
import zipfile

import numpy as np
import pandas as pd

from ig.donnees import aretes


def _zip(tmp_path, sep):
    lignes = [("gvkey1", "gvkey2", "year", "vertscore"),
              (1001, 1002, 2015, 0.30),    # A en amont de B
              (1002, 1001, 2015, 0.05),    # B en amont de A (autre sens, plus faible)
              (1001, 1001, 2015, 1.00),    # soi-même
              (1001, 1003, 2015, 0.20),    # C hors univers
              (1002, 1004, 2016, 0.10)]    # D : même entreprise que B (autre GVKEY) → retiré si même CIK
    p = tmp_path / "v.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("vtnic.txt", "\n".join(sep.join(str(x) for x in l) for l in lignes) + "\n")
    return str(p)


def _lien():
    return pd.DataFrame({"gvkey": ["1001", "1002", "1003", "1004"], "cik": [11, 22, 33, 22]})


def test_lecture_orientee(tmp_path):
    for sep in ("\t", ",", " "):
        d = aretes.vtnic_paires({11, 22}, _zip(tmp_path, sep), _lien())
        d = d.sort_values(["annee", "cik_amont"]).reset_index(drop=True)
        assert list(zip(d["annee"], d["cik_amont"], d["cik_aval"])) == [(2015, 11, 22), (2015, 22, 11)], sep
        assert np.allclose(d["score"], [0.30, 0.05])


def test_amont_aval_dans_le_panneau():
    """aval de i = ses clients probables (i en amont) ; amont = transposée."""
    sim = np.full((3, 3), np.nan)
    sim[0, 1] = 0.3          # 0 fournit 1
    sim[2, 1] = 0.2          # 2 fournit 1
    dispo = np.ones(3, bool)
    v_aval, _ = aretes.topk(sim, dispo, 2)
    v_amont, _ = aretes.topk(sim.T, dispo, 2)
    assert v_aval[0, 0] == 1 and v_aval[1, 0] == -1
    assert list(v_amont[1]) == [0, 2]


def test_code_postal_et_zone_metro():
    """DEC-82 étape 7 : codes postaux des en-têtes (zéro initial perdu, flottants, absents) et zone métropolitaine."""
    import pandas as pd
    from ig.donnees import entetes
    assert [entetes.cp5(x) for x in (7102, 7102.0, "07102", "10017-1234", np.nan, None, "ABC")] == \
        ["07102", "07102", "07102", "10017", None, None, None]
    e = pd.DataFrame({"cik": [1, 1, 2], "date": pd.to_datetime(["2010-02-01", "2015-02-01", "2012-02-01"]),
                      "sic": [1000, 1000, 2000], "ville": ["A", "B", "C"], "etat": ["NJ", "NY", "CA"],
                      "cp": [7102.0, 10017.0, np.nan]})
    _, _, _, cp = entetes.connus_a(e, [1, 2], pd.DatetimeIndex(["2011-01-31", "2016-01-29"]), avec_cp=True)
    assert list(cp[1]) == ["07102", "10017"] and list(cp[2].isna()) == [True, True]
    m = entetes.metro_de_cp()
    if m:                                     # Census présent : Newark et Manhattan dans la même zone (New York)
        assert m["07102"] == m["10017"] == "35620"
