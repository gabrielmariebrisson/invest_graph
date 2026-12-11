"""Règles ajoutées après les relectures manuelles D2 / D3 bis du 30/11/2026."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from ig.donnees.en_main import filiale_du_groupe  # noqa: E402
import fino1_clients_texte as f  # noqa: E402


def test_homonyme_etranger():
    t = "Representative customers include Merck KGaA, IQVIA, Eli Lilly"
    assert f.homonyme_etranger(t, "MERCK", "MERCK & CO., INC.")
    assert not f.homonyme_etranger(t, "IQVIA", "IQVIA HOLDINGS INC.")
    assert not f.homonyme_etranger("sales to LyondellBasell Industries N.V. were 12%", "LYONDELLBASELL INDUSTRIES",
                                   "LyondellBasell Industries N.V.")


def test_sens_liste_de_fournisseurs():
    ph = ("The Company obtains its products from many different suppliers, the largest of which, Pfizer Inc., "
          "accounted for approximately 9% of the Company's revenue in fiscal 2006.")
    assert f.sens("customer", "the largest of which, Pfizer Inc., accounted for approximately 9%", ph, "PFIZER",
                  "PFIZER INC") == "supplier"
    w = "Our largest customer, Wal-Mart Stores, Inc. accounted for 26% of net sales"
    assert f.sens("customer", w, w, "WAL MART STORES", "Walmart Inc.") == "customer"


def test_filiale_du_groupe():
    ns = {1: [["COTERRA", "ENERGY"], ["CABOT", "OIL", "GAS"]], 2: [["CIMAREX", "ENERGY"]],
          3: [["SEAGATE", "TECHNOLOGY"]], 4: [["AVAGO", "TECHNOLOGIES"]], 5: [["FIRST", "HORIZON"], ["FIRST", "TENNESSEE", "NATIONAL"]],
          6: [["METLIFE"]], 7: [["VONTIER"]], 8: [["FORTIVE"]]}
    assert filiale_du_groupe("with Cimarex Energy Co., a Delaware corporation and a subsidiary of the Company", 1, 2, ns)
    assert filiale_du_groupe('Vontier Corporation ("Vontier"), a wholly-owned subsidiary of Fortive Corporation', 7, 8, ns)
    assert not filiale_du_groupe("Avago Technologies International Sales Pte. Limited, a subsidiary of Broadcom Inc.",
                                 3, 4, ns)
    assert not filiale_du_groupe("MetLife Bank, National Association, a subsidiary of MetLife, Inc.", 5, 6, ns)
    assert not filiale_du_groupe(float("nan"), 1, 2, ns)


def test_relecture_30nov():
    """Cas signalés par le sous-agent relecteur-code le 30/11/2026."""
    import pandas as pd
    from ig.donnees import en_main
    # 1. premier mot générique commun : deux groupes distincts
    # (tiers « United Airlines » filiale de la cible ; le déclarant United Rentals n'y est pour rien)
    ns = {1: [["UNITED", "RENTALS"]], 2: [["UNITED", "CONTINENTAL"]]}
    assert not filiale_du_groupe("United Airlines, Inc., a subsidiary of United Continental Holdings", 1, 2, ns)
    # 2. nom d'un seul mot contenu dans le nom du déclarant
    orig = en_main.noms_sec
    en_main.noms_sec = lambda ciks: {10: [["APPLE", "HOSPITALITY", "REIT"]], 11: [["DUN", "BRADSTREET", "NW"]]}
    try:
        # inclusion gardée exprès (voir en_main.auto_mention) : le cas « Apple » est un faux positif CONNU et accepté
        c = pd.DataFrame({"cik": [10, 11], "nom": ["APPLE", "DUN BRADSTREET"]})
        assert en_main.auto_mention(c).tolist() == [True, True]
    finally:
        en_main.noms_sec = orig
    # 3. mot-clé le plus proche de « the largest of which »
    ph = "We buy from suppliers and sell to customers, the largest of which is Walmart Inc., 15% of net sales."
    assert f.sens("customer", "the largest of which is Walmart Inc., 15% of net sales", ph, "WALMART", "Walmart Inc.") \
        == "customer"
