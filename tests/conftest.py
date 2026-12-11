import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ig import charger_config  # noqa: E402


@pytest.fixture
def cfg_synth():
    """Périodes adaptées au panneau synthétique (2012-06 → 2020-05) ; tout est « entraînement » sauf la fin."""
    return charger_config(periodes={"premier_mois_attributs": "2012-06", "entrainement_fin": "2018-12",
                                    "stress": ["2010-01", "2010-02"], "validation": ["2019-01", "2020-04"],
                                    "test": ["2020-05", None]},
                          scoreur={"fenetre_mois": 48, "fenetre_min_mois": 36, "graines": 2, "dim": 32,
                                   "epoques": 120, "epoques_suite": 10, "processus": 2, "lr": 0.003,
                                   "geler_apres": "2018-12"})


@pytest.fixture
def panneau_synth(tmp_path):
    from ig.synthetique import panneau_synthetique
    from ig.donnees.panneau import Panneau

    def fab(**kw):
        d = tmp_path / ("p%d" % len(os.listdir(tmp_path)))
        d.mkdir()
        path = panneau_synthetique(str(d / "panneau.npz"), **kw)
        return Panneau(path)
    return fab


@pytest.fixture(autouse=True)
def _reseau_interdit(monkeypatch):
    """Aucun accès réseau pendant les tests (règle : aucun téléchargement sans accord)."""
    import socket

    def interdit(*a, **k):
        raise RuntimeError("réseau interdit pendant les tests (règle : aucun téléchargement sans accord)")
    monkeypatch.setattr(socket.socket, "connect", interdit)
    monkeypatch.setattr(socket.socket, "connect_ex", interdit)
    monkeypatch.setattr(socket, "create_connection", interdit)


FAMILLES = ("unitaire", "regression", "integration", "bout_en_bout", "securite", "performance")


def pytest_collection_modifyitems(config, items):
    """Chaque test appartient à une famille (30/11/2026) : sans marqueur de famille → « unitaire »."""
    import pytest
    for it in items:
        if not any(it.get_closest_marker(f) for f in FAMILLES):
            it.add_marker(pytest.mark.unitaire)
