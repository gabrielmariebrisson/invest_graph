"""Isolation de la mémoire du système multi-agent pendant les tests (30/11/2026 : les tests de cycle.py archivaient
leurs faux rapports dans la VRAIE mémoire partagée). Tous les scripts lisent IG_VERIF_DIR s'il est défini."""

import pytest


@pytest.fixture(autouse=True)
def memoire_isolee(tmp_path, monkeypatch):
    d = tmp_path / "verification"
    d.mkdir()
    monkeypatch.setenv("IG_VERIF_DIR", str(d))
    return d
