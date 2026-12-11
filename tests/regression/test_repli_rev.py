"""Repli du CA (ig/donnees/sec.py : charger_repli_rev, _faits(doc, repli)) : documents companyfacts synthétiques."""
import os
import sys

import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RACINE)

from ig.donnees import sec  # noqa: E402

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

DEBUT, FIN = "2016-10-01", "2016-12-31"


def _doc(concept="Revenues", faits=(), tax="us-gaap"):
    return {"facts": {tax: {concept: {"units": {"USD": [
        {"start": s, "end": e, "val": v, "filed": f, "form": "10-K"} for s, e, v, f in faits]}}}}}


def _q(doc, repli, cle="rev"):
    t = sec._trimestres(sec._faits(doc, repli))
    return t[t["cle"] == cle].set_index("fin")


def test_companyfacts_vide_repli_present():
    q = _q({"facts": {}}, [(DEBUT, FIN, 307.2e6, "2017-02-24")])
    assert q.loc[pd.Timestamp(FIN), "valeur"] == 307.2e6
    assert q.loc[pd.Timestamp(FIN), "disponible"] == pd.Timestamp("2017-02-24")


def test_companyfacts_retraite_plus_tard_repli_gagne():
    doc = _doc(faits=[(DEBUT, FIN, 999e6, "2017-06-30")])
    q = _q(doc, [(DEBUT, FIN, 307.2e6, "2017-02-24")])
    assert q.loc[pd.Timestamp(FIN), "valeur"] == 307.2e6
    assert q.loc[pd.Timestamp(FIN), "disponible"] == pd.Timestamp("2017-02-24")


def test_companyfacts_depose_plus_tot_gagne():
    doc = _doc(faits=[(DEBUT, FIN, 100e6, "2017-02-10")])
    q = _q(doc, [(DEBUT, FIN, 307.2e6, "2017-02-24")])
    assert q.loc[pd.Timestamp(FIN), "valeur"] == 100e6
    assert q.loc[pd.Timestamp(FIN), "disponible"] == pd.Timestamp("2017-02-10")


@pytest.mark.parametrize("val_cf", [100e6, 500e6])
def test_meme_jour_le_plus_grand_gagne(val_cf):
    # même dépôt : la règle MAX_DU_DEPOT (« un total est ≥ ses parties ») départage ; le repli est la ligne totale
    # du compte de résultat, un concept companyfacts plus petit est une composante (décision du 08/12/2026)
    doc = _doc(faits=[(DEBUT, FIN, val_cf, "2017-02-24")])
    q = _q(doc, [(DEBUT, FIN, 307.2e6, "2017-02-24")])
    assert q.loc[pd.Timestamp(FIN), "valeur"] == max(val_cf, 307.2e6)


def test_ligne_annuelle_cle_rev_a_et_format_debut():
    df = sec._faits({"facts": {}}, [("2016-01-01", "2016-12-31", 1125e6, "2017-02-24")])
    assert df.iloc[0]["debut"] == pd.Timestamp("2016-01-01")
    t = sec._trimestres(df)
    a = t[t["cle"] == "rev_a"]
    assert len(a) == 1 and a.iloc[0]["valeur"] == 1125e6
    assert a.iloc[0]["disponible"] == pd.Timestamp("2017-02-24")


def test_repli_none_identique_et_autres_cles_intactes():
    doc = _doc(faits=[(DEBUT, FIN, 50e6, "2017-02-10")])
    doc["facts"]["us-gaap"]["NetIncomeLoss"] = {"units": {"USD": [
        {"start": DEBUT, "end": FIN, "val": 7.0, "filed": "2017-02-10", "form": "10-K"}]}}
    doc["facts"]["us-gaap"]["Assets"] = {"units": {"USD": [
        {"end": FIN, "val": 9.0, "filed": "2017-02-10", "form": "10-K"}]}}
    a = sec._faits(doc)
    b = sec._faits(doc, None)
    c = sec._faits(doc, [(DEBUT, FIN, 307.2e6, "2017-02-24")])
    pd.testing.assert_frame_equal(a, b)
    ref = a[a["cle"] != "rev"].reset_index(drop=True)
    avec = c[c["cle"] != "rev"].reset_index(drop=True)
    pd.testing.assert_frame_equal(ref, avec)
    assert set(ref["cle"]) == {"ni", "assets"}
    assert sec._faits({"facts": {}}) is None and sec._faits({"facts": {}}, []) is None


def test_charger_repli_reel_maa():
    rep = sec.charger_repli_rev()
    lignes = sorted(rep[912595], key=lambda x: x[1])
    t = [l for l in lignes if l[1] == "2016-12-31" and l[3] == "2017-02-24"]
    trim = [l for l in t if abs(l[2] - 307.198e6) < 1]
    assert len(trim) == 1 and abs(trim[0][2] / 1e6 - 307.2) < 0.01
    assert trim[0][0] == "2016-10-01"
    # début d'un trimestre = lendemain de la fin du précédent
    fins = {l[1]: l for l in lignes if (pd.Timestamp(l[1]) - pd.Timestamp(l[0])).days < 120}
    for _fin, l in fins.items():
        prec = (pd.Timestamp(l[0]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if prec in fins:
            assert fins[prec][1] == prec
    ann = [l for l in lignes if l[1] == "2016-12-31" and l[0] == "2016-01-01"]
    assert len(ann) == 1 and ann[0][2] == 1125348000.0
