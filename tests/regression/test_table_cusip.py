"""table_cusip (ig/donnees/treize_f.py) : garde-fous du rapprochement CUSIP → ticker par le nom d'émetteur ; et
scripts/exporter_explorateur.noms_societes / actuels_verifies : le nom du détenteur actuel d'un symbole n'est gardé que
si son CIK est celui de l'entité. Données SYNTHÉTIQUES (chemins et noms d'émetteurs remplacés), aucun gros fichier."""
import json
import os
import random
import sys
import zipfile

import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "scripts"))

from ig.donnees import treize_f as tf  # noqa: E402

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

# (cusip8, nom déclaré, nombre de lignes)
EMETTEURS = [
    # BEN : vrai CUSIP ; un ETF Franklin déclaré aussi sous « Franklin Resources » (nom principal = fonds)
    ("35461310", "FRANKLIN RESOURCES INC", 100),
    ("35473P10", "FRANKLIN TEMPLETON ETF TR", 50), ("35473P10", "FRANKLIN RESOURCES INC", 5),
    # FMY : fonds fermé, la société cherchée est un fonds
    ("33738910", "FIRST TRUST MLP AND ENERGY INCOME FUND", 40),
    # GE : renommage, même émetteur 369604 que le CUSIP sûr
    ("36960430", "GE AEROSPACE", 100), ("36960430", "GENERAL ELECTRIC CO", 10),
    # GE : nom principal « GE » (un mot court) et émetteur différent → refusé
    ("99999910", "GE", 100), ("99999910", "GENERAL ELECTRIC CO", 10),
    # APA : holding, même nom, nouvel émetteur
    ("03743Q10", "APA CORPORATION", 80),
    # CCEP : nom tronqué à 28 caractères, émetteur différent du CUSIP sûr
    ("19156710", "COCA-COLA EUROPACIFIC PARTNE", 100), ("19156710", "COCA-COLA EUROPACIFIC PARTNERS PLC", 10),
    # BBT : symbole repris par Beacon (émetteur différent, nom principal différent) → refusé
    ("07390210", "BEACON FINANCIAL CORP", 100), ("07390210", "BB&T CORP", 10),
    # ZETA : un autre nom d'une société de l'univers est le nom principal → refusé
    ("11111110", "ALPHA CORP", 100), ("11111110", "ZETA CORP", 5),
    # LB / BBWI : homonymes renommés
    ("07075110", "BATH & BODY WORKS INC", 60),
    # égalités (n = 1) : nom principal à départager de façon stable
    ("22222220", "ALPHA ETF TR", 1), ("22222220", "GAMMA CORP", 1),
]
NOMS = {"BEN": "Franklin Resources Inc", "FMY": "First Trust MLP and Energy Income Fund", "GE": "General Electric Co",
        "APA": "APA Corporation", "CCEP": "Coca-Cola Europacific Partners PLC", "BBT": "BB&T Corp",
        "ALPHA": "Alpha Corp", "ZETA": "Zeta Corp", "LB": "Bath & Body Works Inc", "BBWI": "Bath & Body Works Inc",
        "GAMMA": "Gamma Corp", "SANSNOM": "SANSNOM"}
SURS = {"GE": "36960410", "APA": "03741110", "CCEP": "19999910", "BBT": "05493710"}   # CUSIP de la route PERMNO
PERMNOS = {t: 100 + i for i, t in enumerate(SURS)}


@pytest.fixture
def monde(tmp_path, monkeypatch):
    bcs = tmp_path / "donnees" / "brut" / "bcs_13f"
    der = tmp_path / "donnees" / "derive"
    bcs.mkdir(parents=True)
    der.mkdir(parents=True)
    pd.DataFrame({"ncusip": list(SURS.values()), "permno": [PERMNOS[t] for t in SURS]}).to_parquet(
        bcs / "out_scrape.parquet")
    pd.DataFrame({"ticker": list(SURS), "permno": [PERMNOS[t] for t in SURS], "statut": "ok"}).to_csv(
        der / "permno_ticker.csv", index=False)
    monkeypatch.setattr(tf, "chemin", lambda *p: os.path.join(str(tmp_path), *p))

    def _em(lignes=EMETTEURS):
        d = pd.DataFrame(lignes, columns=["cusip8", "NAMEOFISSUER", "n"])
        d["cle"] = d["NAMEOFISSUER"].map(tf.norm_nom)
        return d
    monkeypatch.setattr(tf, "noms_emetteurs", _em)
    return _em


def _table(actuels=None, tickers=None):
    t, conflits = tf.table_cusip(tickers or list(NOMS), NOMS, actuels)
    return dict(zip(t["cusip8"], t["ticker"])), t, conflits


def test_etf_franklin_refuse_pour_ben(monde):
    m, _, _ = _table()
    assert "35473P10" not in m                 # nom principal = fonds
    assert m["35461310"] == "BEN"              # le vrai CUSIP reste


def test_fonds_ferme_accepte_si_societe_est_un_fonds(monde):
    assert _table()[0]["33738910"] == "FMY"


def test_renommage_meme_emetteur_accepte(monde):
    assert _table()[0]["36960430"] == "GE"     # GE AEROSPACE, 369604 = émetteur du CUSIP sûr


def test_holding_nouvel_emetteur_meme_nom_accepte(monde):
    assert _table()[0]["03743Q10"] == "APA"    # 03743Q ≠ 037411 mais même nom


def test_nom_tronque_accepte(monde):
    assert _table()[0]["19156710"] == "CCEP"   # « … PARTNE » préfixe de « … PARTNERS » ; émetteur ≠ CUSIP sûr


def test_nom_court_et_emetteur_different_refuse(monde):
    m = _table()[0]
    assert "99999910" not in m                 # « GE » : un mot de 2 lettres n'est pas un préfixe valable


def test_symbole_repris_refuse(monde):
    assert "07390210" not in _table()[0]       # Beacon Financial ≠ BB&T : nom et émetteur différents


def test_nom_principal_autre_societe_refuse(monde):
    m = _table()[0]
    assert m["11111110"] == "ALPHA"            # jamais ZETA : nom principal ALPHA CORP, société de l'univers


def test_homonymes_departages_par_actuels(monde):
    assert "07075110" not in _table()[0]                       # sans « actuels » : ambigu, on ne tranche pas
    assert _table(actuels={"BBWI"})[0]["07075110"] == "BBWI"
    assert _table(actuels={"LB"})[0]["07075110"] == "LB"
    assert "07075110" not in _table(actuels=set())[0]          # aucun actuel : repli sur les deux → ambigu


def test_reproductible_meme_avec_ordre_different(monde, monkeypatch):
    t1 = _table(actuels={"BBWI"})[1]
    t2 = _table(actuels={"BBWI"})[1]
    pd.testing.assert_frame_equal(t1, t2)
    lignes = list(EMETTEURS)
    for graine in range(5):
        random.Random(graine).shuffle(lignes)
        monkeypatch.setattr(tf, "noms_emetteurs", lambda l=list(lignes): monde(l))
        t3 = _table(actuels={"BBWI"})[1]
        pd.testing.assert_frame_equal(t1.sort_values("cusip8").reset_index(drop=True),
                                      t3.sort_values("cusip8").reset_index(drop=True))


def test_cas_limite_aucun_emetteur_et_nom_inconnu(monde, monkeypatch):
    monkeypatch.setattr(tf, "noms_emetteurs", lambda: monde([]))
    t, conflits = tf.table_cusip(["GE", "SANSNOM"], NOMS, None)
    assert set(t["ticker"]) == {"GE"}          # seule la route PERMNO ; SANSNOM (nom = ticker) ignoré
    assert len(conflits) == 0


# ---------------------------------------------------------------- scripts/exporter_explorateur
@pytest.fixture
def explorateur(tmp_path, monkeypatch):
    import exporter_explorateur as ee
    sec = tmp_path / "donnees" / "brut" / "sec"
    der = tmp_path / "donnees" / "derive"
    sec.mkdir(parents=True)
    der.mkdir(parents=True)
    champs = ["cik", "name", "ticker", "exchange"]
    lignes = [[1583708, "SentinelOne, Inc.", "S", "NYSE"], [320193, "Apple Inc.", "AAPL", "Nasdaq"],
              [999, "Autre Societe", "ZZZ", "NYSE"]]
    (sec / "company_tickers_exchange.json").write_text(json.dumps({"fields": champs, "data": lignes}))
    pd.DataFrame({"symbole": ["S", "AAPL", "ZZZ", "NOCIK"], "cik": [101830, 320193, 12345, None]}).to_parquet(
        der / "univers_symboles.parquet")
    pd.DataFrame({"symbole": ["OLD"], "cik": [555], "nom_sec": ["Vieille Societe"], "nom_wiki": [None]}).to_csv(
        der / "sorties_index.csv", index=False)
    with zipfile.ZipFile(sec / "submissions.zip", "w") as z:
        z.writestr("CIK0000101830.json", json.dumps({"name": "SPRINT CORP"}))
        z.writestr("CIK0000012345.json", json.dumps({"name": "ZZZ ANCIEN NOM"}))
    monkeypatch.setattr(ee, "chemin", lambda *p: os.path.join(str(tmp_path), *p))
    return ee


def test_nom_detenteur_actuel_refuse_si_cik_different(explorateur):
    n = explorateur.noms_societes(["S", "ZZZ"])
    assert n["S"] == "SPRINT CORP"             # SentinelOne a repris le symbole S : nom de Sprint
    assert n["ZZZ"] == "ZZZ ANCIEN NOM"        # CIK 12345 ≠ 999


def test_nom_detenteur_actuel_garde_si_meme_cik(explorateur):
    assert explorateur.noms_societes(["AAPL"])["AAPL"] == "Apple Inc."


def test_noms_radies_et_cik_absent(explorateur):
    n = explorateur.noms_societes(["T:OLD", "NOCIK"])
    assert n["T:OLD"] == "Vieille Societe"
    assert n["NOCIK"] == "NOCIK"               # ni CIK ni nom : le ticker lui-même


def test_actuels_verifies(explorateur):
    assert explorateur.actuels_verifies(["S", "AAPL", "ZZZ", "NOCIK", "INCONNU"]) == {"AAPL"}
    assert explorateur.actuels_verifies([]) == set()
