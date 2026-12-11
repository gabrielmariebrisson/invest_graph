"""Un test par motif CORRIGÉ du catalogue d'erreurs (resultats/verification/catalogue_erreurs.md), cas réel en miniature.
Autonome : n'importe rien de tests/test_liens_d2.py."""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RACINE, "scripts"))

from ig.donnees import en_main, noeuds_annexes  # noqa: E402
import fino1_clients_texte as f  # noqa: E402

pytestmark = [pytest.mark.regression, pytest.mark.rapide]


# --- noeuds_annexes.etat : vraie fonction, entrées miniatures -------------------------------------------------------
def _contrats(monkeypatch, lignes):
    u = pd.DataFrame(lignes, columns=["trimestre", "cik", "defense", "obligation"])
    monkeypatch.setattr(noeuds_annexes, "contrats_federaux", lambda cik_ent: u)


def _appel_etat(trimestres_par_cik, monkeypatch):
    lignes = [(t, c, True, 10.0) for c, ts in trimestres_par_cik.items() for t in ts]
    _contrats(monkeypatch, lignes)
    dates = pd.DatetimeIndex(["2021-06-30"])
    dispo = np.ones((1, 2), bool)
    rev = np.full((1, 2), 1000.0)
    return noeuds_annexes.etat({100: [0], 200: [1]}, dates, dispo, rev)


TRI = ["2019_T1", "2019_T2", "2019_T3", "2019_T4", "2020_T1", "2020_T2", "2020_T3", "2020_T4"]


def test_etat_somme_series_desalignees_pas_de_nan(monkeypatch):
    """25 476 NaN dans W_etat : une société absente d'un des 4 trimestres donnait NaN avec sum() de Series."""
    out, col = _appel_etat({100: TRI, 200: TRI[:6] + ["2020_T4"]}, monkeypatch)  # 200 absente de 2020_T3 (3 trim. sur 4)
    W = out["W_etat"]
    assert np.isfinite(W).all() and np.isfinite(out["Z_etat"]).all()
    assert W[0, 0, 0] == pytest.approx(40 / 1000)     # 4 trimestres x 10
    assert W[0, 1, 0] == pytest.approx(30 / 1000)     # 3 trimestres, pas NaN


def test_etat_trimestres_non_contigus(monkeypatch):
    """Un trimestre absent de la table décalait la fenêtre « 12 mois » : la date est alors ignorée (0)."""
    trous = [t for t in TRI if t != "2019_T4"] + ["2021_T1"]   # 8 trimestres visibles mais non contigus
    out, _ = _appel_etat({100: trous}, monkeypatch)
    assert not out["W_etat"].any() and not out["Z_etat"].any()


def test_etat_sans_table_renvoie_vide(monkeypatch):
    """Cas limite : fichier USAspending absent."""
    monkeypatch.setattr(noeuds_annexes, "contrats_federaux", lambda c: None)
    assert noeuds_annexes.etat({}, pd.DatetimeIndex(["2021-06-30"]), np.ones((1, 1), bool), np.ones((1, 1))) == ({}, None)


def test_rouge_somme_series_ancienne_version():
    """Preuve rouge : l'ancien code (sum de Series d'index différents) donne NaN, la version corrigée non."""
    a = pd.Series({100: 10.0, 200: 10.0})
    b = pd.Series({100: 10.0})
    assert np.isnan(sum([a, b])[200])        # ancien comportement
    assert pd.concat([a, b]).groupby(level=0).sum()[200] == 10.0         # corrigé


# --- fino1_clients_texte ---------------------------------------------------------------------------------------------
def test_homonyme_etranger_merck_kgaa():
    t = "Representative customers include Merck KGaA, IQVIA, Eli Lilly"
    assert f.homonyme_etranger(t, "MERCK", "MERCK & CO., INC.")
    assert not f.homonyme_etranger(t, "IQVIA", "IQVIA HOLDINGS INC.")                 # légitime
    assert not f.homonyme_etranger("sales to Merck & Co., Inc. were 12%", "MERCK", "MERCK & CO., INC.")


def test_sens_largest_of_which():
    ph = ("The Company obtains its products from many different suppliers, the largest of which, Pfizer Inc., "
          "accounted for approximately 9% of the Company's revenue.")
    assert f.sens("customer", "the largest of which, Pfizer Inc., accounted for approximately 9%", ph, "PFIZER",
                  "PFIZER INC") == "supplier"
    ph2 = "We buy from suppliers and sell to customers, the largest of which is Walmart Inc., 15% of net sales."
    assert f.sens("customer", "the largest of which is Walmart Inc., 15% of net sales", ph2, "WALMART",
                  "Walmart Inc.") == "customer"                                         # mot-clé le plus proche
    w = "Our largest customer, Wal-Mart Stores, Inc. accounted for 26% of net sales"
    assert f.sens("customer", w, w, "WAL MART STORES", "Walmart Inc.") == "customer"


def test_part_des_revenus_venant_de_la_cible():
    """Le motif de lire_fino1 est inline : on le reconstruit à l'identique avec motif_nom (logique extraite)."""
    src = open(os.path.join(RACINE, "scripts", "fino1_clients_texte.py"), encoding="utf-8").read()
    assert "(?:were|was|is|" in src and "attributable|derived" in src     # garde-fou : le motif existe encore
    def motif(nom):
        return (r"(?:%|percent)[^.;]{0,40}\bof\s+(?:(?:our|the|its|total|net)\s+)*(?:revenues?|sales)\s+"
                r"(?:from|to|with)\s+(?:[\w-]+\s+){0,2}" + f.motif_nom(nom) + r"[^.;]{0,40}\b(?:were|was|is|"
                r"are)\s+(?:attributable|derived|related|generated|due)\b")
    msci = "Approximately 87% of our revenues from BlackRock were attributable to ETF fees."
    assert re.search(motif("BLACKROCK"), msci, re.I)
    vrai = "BlackRock accounted for 12% of our revenues in 2019."
    assert not re.search(motif("BLACKROCK"), vrai, re.I)
    assert not re.search(motif("BLACKROCK"), "", re.I)                                   # citation vide


# --- en_main ---------------------------------------------------------------------------------------------------------
def test_auto_mention(monkeypatch):
    monkeypatch.setattr(en_main, "noms_sec", lambda ciks: {1: [["MOODYS"], ["DUN", "BRADSTREET"]], 2: [["INTEL"]]})
    c = pd.DataFrame({"cik": [1, 2, 2], "nom": ["DUN BRADSTREET", "ALTERA", "INTEL"]})
    assert en_main.auto_mention(c).tolist() == [True, False, True]     # ancien nom ; tiers ; propre nom
    assert en_main.auto_mention(c.iloc[0:0]).tolist() == []             # vide


NS = {1: [["COTERRA", "ENERGY"]], 2: [["CIMAREX", "ENERGY"]], 3: [["SEAGATE", "TECHNOLOGY"]],
      4: [["AVAGO", "TECHNOLOGIES"]], 5: [["UNITED", "RENTALS"]], 6: [["UNITED", "CONTINENTAL"]],
      7: [["VONTIER"]], 8: [["FORTIVE"]]}


def test_filiale_du_groupe():
    assert en_main.filiale_du_groupe("Cimarex Energy Co., a subsidiary of the Company", 1, 2, NS)
    assert en_main.filiale_du_groupe('Vontier Corporation, a wholly-owned subsidiary of Fortive Corporation', 7, 8, NS)
    # tiers : Avago filiale de Broadcom, ni Seagate ni Avago ne sont du même groupe
    assert not en_main.filiale_du_groupe("Avago Technologies, a subsidiary of Broadcom Inc.", 3, 4, NS)
    # premier mot générique « United » commun à deux groupes distincts
    assert not en_main.filiale_du_groupe("United Airlines, Inc., a subsidiary of United Continental Holdings", 5, 6, NS)


def test_filiale_citation_nan_ou_vide():
    assert not en_main.filiale_du_groupe(float("nan"), 1, 2, NS)
    assert not en_main.filiale_du_groupe("", 1, 2, NS)
    assert not en_main.filiale_du_groupe(None, 1, 2, NS)


@pytest.mark.parametrize("membre", ["NonsegmentItems", "TotalSegments", "NonGuarantorSubsidiaries", "ConsolidatedEntities",
                                    "IntersegmentEliminationMember"])
def test_pseudo_segment_detecte(membre):
    assert re.search(en_main.PSEUDO_SEGMENT, membre, re.I)


@pytest.mark.parametrize("membre", ["AutomotiveSegment", "CloudServices", "Pharmaceuticals", "NorthAmerica"])
def test_vrai_segment_conserve(membre):
    assert not re.search(en_main.PSEUDO_SEGMENT, membre, re.I)


# --- scripts/reconstruire_panneau.ciks -------------------------------------------------------------------------------
def test_ciks_inclut_cik_manuels(tmp_path, monkeypatch):
    import reconstruire_panneau as rp
    (tmp_path / "donnees" / "derive").mkdir(parents=True)
    (tmp_path / "donnees" / "brut" / "sp500").mkdir(parents=True)
    pd.DataFrame({"cik": [1.0, np.nan]}).to_parquet(tmp_path / "donnees" / "derive" / "univers_symboles.parquet")
    pd.DataFrame({"cik": [2]}).to_csv(tmp_path / "donnees" / "derive" / "sorties_index.csv", index=False)
    (tmp_path / "donnees" / "brut" / "sp500" / "cik_manuels.csv").write_text("# 21st Century Fox\ncik\n1308161\n")
    monkeypatch.setattr(rp, "chemin", lambda *p: os.path.join(str(tmp_path), *p))
    assert rp.ciks() == {1, 2, 1308161}
