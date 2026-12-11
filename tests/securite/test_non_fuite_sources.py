"""Non-fuite du futur pour les sources datées (audit de l'architecte, 09/12/2026).
Principe : la valeur calculée à la décision d ne change pas si l'on supprime toutes les données publiées après
(d − délai) ; et une donnée publiée juste après la limite n'est pas vue. Données synthétiques en dossier temporaire,
`chemin` remplacé dans les modules concernés ; aucun gros fichier, aucun réseau."""
import os

import numpy as np
import pandas as pd
import pytest

from ig.donnees import en_main, plus

pytestmark = [pytest.mark.securite, pytest.mark.rapide]


@pytest.fixture
def racine(tmp_path, monkeypatch):
    """Dossier racine factice : toute lecture via `chemin(...)` des deux modules y est redirigée."""
    def _chemin(*a):
        return str(tmp_path.joinpath(*a))
    monkeypatch.setattr(en_main, "chemin", _chemin)
    monkeypatch.setattr(plus, "chemin", _chemin)
    return tmp_path


def _ecrire(racine, rel, df):
    p = racine.joinpath(*rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)


# ------------------------------------------------------------------------------------------------- PPI (6 mois)
def _ppi_df(mois_fin):
    mois = pd.period_range("2019-01", mois_fin, freq="M")
    return pd.DataFrame({"mois": [str(m) for m in mois], "naics3": "325",
                         "indice": 100 * 1.01 ** np.arange(len(mois))})


def _appel_ppi(racine, df, dates):
    _ecrire(racine, ("donnees", "derive", "ppi_industries.parquet"), df)
    M = len(dates)
    r = en_main.ppi(np.full((M, 1), 2834.0), np.zeros((M, 1)), pd.DatetimeIndex(dates), M, 1, retard_mois=6)
    return r["ppi_croissance_12m"]


def test_ppi_supprimer_le_posterieur(racine):
    # décision 2020-12 → mois 2020-06 ; tout ce qui suit 2020-06 est supprimé
    complet = _ppi_df("2021-06")
    complet.loc[complet["mois"] > "2020-06", "indice"] *= 5.0           # futur très différent
    tronque = complet[complet["mois"] <= "2020-06"]
    a = _appel_ppi(racine, complet, ["2020-12-31"])
    b = _appel_ppi(racine, tronque, ["2020-12-31"])
    assert np.isfinite(a).all() and a[0, 0] == pytest.approx(b[0, 0])


def test_ppi_donnee_juste_apres_la_limite_non_vue(racine):
    # le mois m−5 (2020-07) n'est pas lu pour la décision de 2020-12 ; seul m−6 (2020-06) l'est
    base = _ppi_df("2020-06")
    plus_un = pd.concat([base, pd.DataFrame({"mois": ["2020-07"], "naics3": "325", "indice": [1e6]})])
    a = _appel_ppi(racine, base, ["2020-12-31"])
    b = _appel_ppi(racine, plus_un, ["2020-12-31"])
    assert b[0, 0] == pytest.approx(a[0, 0])
    assert a[0, 0] == pytest.approx(np.log(1.01 ** 12))


def test_ppi_mois_limite_absent_donne_nan(racine):
    # données seulement jusqu'à m−7 : la valeur est NaN, pas un repli sur un mois plus récent
    r = _appel_ppi(racine, _ppi_df("2020-05"), ["2020-12-31"])
    assert np.isnan(r).all()


# ------------------------------------------------------------------------------------------------- FTD (30 j)
def _ftd(racine, lignes, dates, cap=1e9):
    d = pd.DataFrame(lignes, columns=["ticker", "date", "valeur_usd"])
    d["date"] = pd.to_datetime(d["date"])
    _ecrire(racine, ("donnees", "derive", "ftd_quotidien.parquet"), d)
    p = racine / "donnees" / "derive" / "cusip_entites.csv"
    pd.DataFrame({"ticker": ["AAA"], "cusip": ["1"]}).to_csv(p, index=False)
    M = len(dates)
    return en_main.ftd({"AAA": 0}, pd.DatetimeIndex(dates), np.full((M, 1), cap), M, 1)


DEBUT = ("AAA", "2020-01-02", 1e3)      # fixe le début de couverture


def test_ftd_supprimer_le_posterieur(racine):
    dates = ["2020-10-31", "2020-11-30", "2020-12-31"]
    lignes = [DEBUT] + [("AAA", f"2020-{m:02d}-15", 1e6 * m) for m in range(2, 12)]
    futur = [("AAA", "2020-12-15", 9e9), ("AAA", "2021-03-01", 9e9)]
    limite = pd.Timestamp(dates[-1]) - pd.Timedelta(days=30)
    a = _ftd(racine, lignes + futur, dates)
    b = _ftd(racine, [x for x in lignes + futur if pd.Timestamp(x[1]) <= limite], dates)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], equal_nan=True)


def test_ftd_limite_exacte(racine):
    # décision 2020-12-31 → visibilité 2020-12-01 ; fenêtre (2020-11-01, 2020-12-01]
    dates = ["2020-12-31"]
    dedans = _ftd(racine, [DEBUT, ("AAA", "2020-12-01", 1e6)], dates)["ftd_valeur_cap"]
    apres = _ftd(racine, [DEBUT, ("AAA", "2020-12-02", 1e6)], dates)["ftd_valeur_cap"]
    assert dedans[0, 0] == pytest.approx(np.log1p(1e4 * 1e6 / 1e9))
    assert apres[0, 0] == 0.0                                   # règlement le lendemain de la limite : non vu


def test_ftd_avant_couverture_nan(racine):
    r = _ftd(racine, [("AAA", "2020-12-01", 1e6)], ["2020-12-31"])["ftd_valeur_cap"]
    assert np.isnan(r).all()    # fin_vis − 30 j < début des données


# ------------------------------------------------------------------------------------------------- QCEW (1er déc. N+1)
def _qcew_df(annees, sal):
    return pd.DataFrame([dict(annee=a, naics="325", niveau=3, emploi=100.0, salaire_moyen=s,
                              publication=pd.Timestamp(f"{a + 1}-12-01")) for a, s in zip(annees, sal)])


def _appel_qcew(racine, df, dates):
    _ecrire(racine, ("donnees", "derive", "qcew_secteurs.parquet"), df)
    M = len(dates)
    return en_main.qcew(np.full((M, 1), 2834.0), np.ones((M, 1)), pd.DatetimeIndex(dates), M, 1)["qcew_croissance_salaire"]


def test_qcew_supprimer_le_posterieur(racine):
    complet = _qcew_df(range(2013, 2020), [100, 110, 130, 200, 90, 400, 50])
    dates = ["2016-11-30", "2017-06-30", "2018-03-31"]
    a = _appel_qcew(racine, complet, dates)
    # publiées après la dernière décision (2018-03-31) : années ≥ 2017 (pub. 2018-12-01)
    b = _appel_qcew(racine, complet[complet["publication"] < pd.Timestamp(dates[-1])], dates)
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_qcew_publication_stricte(racine):
    df = _qcew_df(range(2013, 2017), [100, 110, 130, 200])        # 2015 publiée le 2016-12-01
    r = _appel_qcew(racine, df, ["2016-12-01", "2016-12-02"])
    assert r[0, 0] == pytest.approx(np.log(110 / 100))             # le jour même : pas encore vue
    assert r[1, 0] == pytest.approx(np.log(130 / 110))             # le lendemain : vue


# ------------------------------------------------------------------------------------------------- CFTC (+7 j)
def _cftc_df(rapports, nets):
    d = pd.to_datetime(rapports)
    return pd.DataFrame({"marche": "sp500", "date_rapport": d, "publication": d + pd.Timedelta(days=7), "net": nets})


def _tous_marches(rap, nets):
    return pd.concat([_cftc_df(rap, nets).assign(marche=m) for m in ("sp500", "ust10", "wti", "or", "usd")])


def test_cftc_supprimer_le_posterieur(racine):
    rap = ["2020-11-03", "2020-11-10", "2020-11-17", "2020-11-24", "2020-12-01"]
    nets = [1.0, 2.0, 3.0, 4.0, 5.0]
    dates = pd.DatetimeIndex(["2020-11-20", "2020-11-30"])
    _ecrire(racine, ("donnees", "derive", "cftc_positions.parquet"), _cftc_df(rap, nets))
    a = en_main._a_la_date(plus._cftc("sp500"), dates)
    # publiés après la dernière décision : rapports du 24/11 (pub. 12-01) et 01/12
    _ecrire(racine, ("donnees", "derive", "cftc_positions.parquet"), _cftc_df(rap[:3], nets[:3]))
    b = en_main._a_la_date(plus._cftc("sp500"), dates)
    np.testing.assert_allclose(a, b)
    assert list(a) == [2.0, 3.0]    # 10/11 publié le 17/11 ; 17/11 publié le 24/11


def test_cftc_rapport_du_mardi_non_vu_avant_sept_jours(racine):
    _ecrire(racine, ("donnees", "derive", "cftc_positions.parquet"), _cftc_df(["2020-11-03", "2020-11-10"], [1.0, 2.0]))
    s = plus._cftc("sp500")
    dates = pd.DatetimeIndex(["2020-11-16", "2020-11-17"])          # le rapport du 10/11 est publié le 17/11
    assert list(en_main._a_la_date(s, dates)) == [1.0, 2.0]


def test_cftc_via_facteurs_mensuels(racine):
    rap = pd.date_range("2020-09-01", "2021-02-23", freq="7D")
    nets = np.arange(len(rap), dtype=float) ** 2
    dates = pd.DatetimeIndex(["2020-10-31", "2020-11-30", "2020-12-31"])
    _ecrire(racine, ("donnees", "derive", "cftc_positions.parquet"), _tous_marches(rap, nets))
    a = plus.facteurs_mensuels(dates)["cftc_sp500"]
    futur = rap + pd.Timedelta(days=7) > dates[-1]
    _ecrire(racine, ("donnees", "derive", "cftc_positions.parquet"), _tous_marches(rap[~futur], nets[~futur]))
    b = plus.facteurs_mensuels(dates)["cftc_sp500"]
    np.testing.assert_allclose(a, b, equal_nan=True)
    assert np.isfinite(a[1:]).all()


def test_cftc_fichier_absent_nan(racine):
    assert plus._cftc("sp500") is None
    assert np.isnan(en_main._a_la_date(None, pd.DatetimeIndex(["2020-11-30"]))).all()


# ------------------------------------------------------------------------------------------------- TNIC (1er juillet y+1)
def _tnic(annees_paires, dates):
    """Entreprise 0 ; pairs 1-3 (année 2018) ou 2-4 (année 2019) ; ratio « bm » = indice de l'entreprise."""
    paires = {2018: (np.array([0, 0, 0]), np.array([1, 2, 3]), None),
              2019: (np.array([0, 0, 0]), np.array([2, 3, 4]), None)}
    paires = {y: v for y, v in paires.items() if y in annees_paires}
    M = len(dates)
    x = np.array([10.0, 1.0, 2.0, 3.0, 100.0])
    Ff = {"bm": np.tile(x, (M, 1))}
    return en_main.valeur_relative_tnic(Ff, paires, pd.DatetimeIndex(dates), np.ones((M, 5), bool), M, 5,
                                        cols=["bm"])["bm_tnic"]


def test_tnic_juin_lit_annee_y_moins_1_et_supprimer_le_posterieur(racine):
    dates = ["2020-06-30"]
    a = _tnic({2018, 2019}, dates)
    b = _tnic({2018}, dates)                                 # année 2019 (non utilisable avant 2020-07-01) supprimée
    assert a[0, 0] == pytest.approx(10 - 2.0) and b[0, 0] == pytest.approx(a[0, 0])   # médiane(1,2,3) = 2


def test_tnic_juillet_lit_annee_y(racine):
    r = _tnic({2018, 2019}, ["2020-07-31"])
    assert r[0, 0] == pytest.approx(10 - 3.0)                # médiane(2,3,100) = 3 : paires 2019


def test_tnic_sans_paires_ou_pas_assez_de_pairs(racine):
    assert np.isnan(_tnic(set(), ["2020-06-30"])).all()


def test_tnic_annee_future_seule_non_utilisee(racine):
    # seule l'année 2019 existe ; décision de juin 2020 → an = min(2018, 2019) = 2018 absent → NaN
    assert np.isnan(_tnic({2019}, ["2020-06-30"])).all()


# ------------------------------------------------------------------------------------------------- 13F (rdate + 45 j)
def _detenteurs(racine, d, dates):
    _ecrire(racine, ("donnees", "derive", "detenteurs_trimestres.parquet"), d)
    M = len(dates)
    return en_main.detenteurs({"AAA": 0}, pd.DatetimeIndex(dates), M, 1)


def _det_df(rdates, vals):
    return pd.DataFrame({"ticker": "AAA", "rdate": pd.to_datetime(rdates),
                         "rotation_detenteurs": vals, "flux_detenteurs": vals})


def test_13f_supprimer_le_posterieur(racine):
    rd = ["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31"]
    dates = ["2020-08-31", "2020-10-31", "2020-11-30"]
    a = _detenteurs(racine, _det_df(rd, [1.0, 2.0, 3.0, 4.0]), dates)
    # visible = rdate + 45 j : 2020-09-30 → 11-14 ≤ 11-30 (gardé) ; 2020-12-31 → 2021-02-14 (supprimé)
    b = _detenteurs(racine, _det_df(rd[:3], [1.0, 2.0, 3.0]), dates)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], equal_nan=True)
    assert list(a["rotation_detenteurs"][:, 0]) == [2.0, 2.0, 3.0]    # 06-30 → 08-14 ; 09-30 → 11-14


def test_13f_limite_45_jours(racine):
    d = _det_df(["2020-06-30"], [7.0])                       # visible le 2020-08-14
    r = _detenteurs(racine, d, ["2020-08-13", "2020-08-14", "2020-08-15"])["flux_detenteurs"][:, 0]
    assert np.isnan(r[0]) and r[1] == 7.0 and r[2] == 7.0


def test_13f_perime_apres_200_jours(racine):
    r = _detenteurs(racine, _det_df(["2020-06-30"], [7.0]), ["2021-03-31"])["flux_detenteurs"][:, 0]
    assert np.isnan(r[0])


def test_13f_regle_panneau_rdate_plus_45_et_fdate():
    """Règle de noeuds/panneau (panneau.py:1213-1218), reproduite à l'identique sur un petit DataFrame :
    première décision ≥ rdate + 45 j ; positions déposées (fdate) au plus tard à cette décision."""
    dates_d = pd.DatetimeIndex(["2020-08-13", "2020-08-14", "2020-09-30"])
    rd = pd.Timestamp("2020-06-30")
    g = pd.DataFrame({"gerant": [1, 2, 3], "fdate": pd.to_datetime(["2020-08-01", "2020-08-14", "2020-08-15"])})
    a0 = int(np.searchsorted(dates_d.values, np.datetime64(rd + pd.Timedelta(days=45))))
    assert dates_d[a0] == pd.Timestamp("2020-08-14")                       # pas la décision du 13/08
    vu = g[g["fdate"] <= dates_d[a0]]
    assert list(vu["gerant"]) == [1, 2]                                   # dépôt du 15/08 non vu (amendement tardif)
    # supprimer les dépôts postérieurs à la décision ne change rien
    g2 = g[g["fdate"] <= dates_d[a0]]
    assert list(g2[g2["fdate"] <= dates_d[a0]]["gerant"]) == list(vu["gerant"])
