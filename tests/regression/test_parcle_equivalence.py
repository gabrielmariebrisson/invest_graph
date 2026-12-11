"""sec.ParCle (faits d'une société groupés par clé) doit donner EXACTEMENT les mêmes résultats que le DataFrame.
Motif : l'optimisation passait ParCle à des fonctions qui filtraient faits_cik[faits_cik["cle"] == cle] -> TypeError
(unhashable DataFrame). Correctif : tous les filtres par clé passent par sec._sel. Test garde sur le source."""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RACINE)

from ig.donnees import en_main, sec  # noqa: E402

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

FINS = pd.date_range("2014-03-31", periods=24, freq="QE")
DATES = pd.date_range("2016-01-01", "2020-06-01", freq="MS")


def _faits():
    rng = np.random.default_rng(0)
    lignes = []
    for cle, base in [("ni", 10.0), ("rev", 100.0), ("oi", 15.0), ("gp", 40.0)]:
        for i, f in enumerate(FINS):
            v = base * (1 + 0.03 * i) + rng.normal(0, base * 0.05) + (base * 0.2 if i % 4 == 3 else 0)
            lignes.append((cle, f, v, f + pd.Timedelta(days=40)))
    for f in FINS[3::4]:                                   # annuel publié (rev_a)
        lignes.append(("rev_a", f, 400.0, f + pd.Timedelta(days=60)))
    return pd.DataFrame(lignes, columns=["cle", "fin", "valeur", "disponible"])


@pytest.fixture(scope="module")
def df():
    return _faits()


def _egal(a, b):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif isinstance(a, tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _egal(x, y)
    else:
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("cle", ["rev", "ni", "oi", "gp"])
def test_series_cle_identique(df, cle):
    s = series_ref = sec.series_cle(df, cle)
    assert len(series_ref) > 0
    _egal(s, sec.series_cle(sec.ParCle(df), cle))


@pytest.mark.parametrize("cle", ["rev", "ni"])
def test_trimestre_yoy_identique(df, cle):
    ref = sec.trimestre_yoy(df, cle, DATES)
    assert np.isfinite(ref[0]).any()
    _egal(ref, sec.trimestre_yoy(sec.ParCle(df), cle, DATES))


@pytest.mark.parametrize("cle", ["rev", "oi", "gp"])
def test_sel_identique(df, cle):
    a = sec._sel(df, cle)
    b = sec._sel(sec.ParCle(df), cle)
    assert len(a) > 0
    _egal(a.reset_index(drop=True), b.reset_index(drop=True))
    assert list(a.columns) == list(b.columns)


def test_sel_cle_absente_vide_memes_colonnes(df):
    a = sec._sel(df, "inconnue")
    b = sec._sel(sec.ParCle(df), "inconnue")
    assert len(a) == 0 and len(b) == 0
    assert list(a.columns) == list(b.columns)


def test_sue_cik_identique(df):
    ref = en_main.sue_cik(df, DATES)
    assert np.isfinite(ref).any()
    _egal(ref, en_main.sue_cik(sec.ParCle(df), DATES))


def test_beta_ventes_pib_identique(df):
    trim = pd.period_range("2013Q1", "2021Q1", freq="Q")
    rng = np.random.default_rng(1)
    pib = {k: pd.Series(rng.normal(0.02, 0.01, len(trim)), index=trim) for k in range(len(DATES))}
    ref = en_main.beta_ventes_pib(df, DATES, pib)
    assert np.isfinite(ref).any()
    _egal(ref, en_main.beta_ventes_pib(sec.ParCle(df), DATES, pib))


def test_limite_faits_vides_et_cle_absente(df):
    vide = df.iloc[:0]
    assert np.isnan(en_main.sue_cik(vide, DATES)).all()
    assert np.isnan(en_main.sue_cik(sec.ParCle(vide), DATES)).all()
    assert np.isnan(en_main.sue_cik(sec.ParCle(df[df.cle != "ni"]), DATES)).all()
    g1, g2 = sec.trimestre_yoy(sec.ParCle(df), "inconnue", DATES)
    assert np.isnan(g1).all() and np.isnan(g2).all()


# ---- garde (AST : ignore commentaires et docstrings) : aucun filtre ["cle"] == sur les faits d'UNE société hors sec._sel
VARIABLES_UNE_SOCIETE = {"faits_cik", "g"}
# variable f = tableau de TOUTES les sociétés (jamais un ParCle) : exceptions explicites (fichier, variable)
EXCEPTIONS = {("en_main.py", "f"), ("plus.py", "f")}


def _filtres_cle(source):
    """[(ligne, variable)] pour chaque expression  v[v["cle"] == ...]."""
    import ast
    out = []
    for nd in ast.walk(ast.parse(source)):
        if (isinstance(nd, ast.Subscript) and isinstance(nd.value, ast.Name) and isinstance(nd.slice, ast.Compare)
                and isinstance(nd.slice.left, ast.Subscript) and isinstance(nd.slice.left.value, ast.Name)
                and nd.slice.left.value.id == nd.value.id
                and isinstance(nd.slice.left.slice, ast.Constant) and nd.slice.left.slice.value == "cle"):
            out.append((nd.lineno, nd.value.id))
    return out


def test_garde_aucun_filtre_cle_direct_sur_faits_dune_societe():
    fautes = []
    for chemin in sorted(glob.glob(os.path.join(RACINE, "ig", "donnees", "*.py"))):
        nom = os.path.basename(chemin)
        for n, var in _filtres_cle(open(chemin, encoding="utf-8").read()):
            if nom == "sec.py" and n == _ligne_sel():
                continue                                   # sec._sel lui-même (branche DataFrame)
            if (nom, var) in EXCEPTIONS:
                continue
            fautes.append(f"{nom}:{n} variable '{var}'" + (" (faits d'une société)" if var in VARIABLES_UNE_SOCIETE else ""))
    assert not fautes, "filtre direct par clé hors sec._sel :\n" + "\n".join(fautes)


def _ligne_sel():
    import inspect
    return inspect.getsourcelines(sec._sel)[1] + 1


def test_garde_detecte_le_motif_fautif():
    assert _filtres_cle('q = faits_cik[faits_cik["cle"] == cle]') == [(1, "faits_cik")]
    assert _filtres_cle("x = g[g['cle']=='rev']") == [(1, "g")]
    assert not _filtres_cle('q = sec._sel(g, "rev")')
    assert not _filtres_cle('"""faits_cik[faits_cik["cle"] == cle]"""\n# g[g["cle"] == 1]')
