"""scripts/cycle.py (machine à états de la boucle de correction) via subprocess, avec un faux fichier de test."""
import json
import os
import subprocess
import sys

import pytest
import yaml

pytestmark = [pytest.mark.unitaire, pytest.mark.rapide]

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(RACINE, "scripts", "cycle.py")
ETAT = os.path.join(RACINE, "resultats", "verification", "tache_courante.json")


@pytest.fixture(autouse=True)
def etat_isole():
    existait = os.path.exists(ETAT)
    sauve = open(ETAT, "rb").read() if existait else None
    if existait:
        os.remove(ETAT)
    yield
    if sauve is None:
        if os.path.exists(ETAT):
            os.remove(ETAT)
    else:
        open(ETAT, "wb").write(sauve)


def cyc(*args):
    return subprocess.run([sys.executable, SCRIPT, *args], cwd=RACINE, capture_output=True, text=True, timeout=120)


def etat():
    return json.load(open(os.path.join(os.environ["IG_VERIF_DIR"], "tache_courante.json"), encoding="utf-8"))


def faux_test(tmp_path, corps, nom="test_faux.py"):
    p = tmp_path / nom
    p.write_text("def test_x():\n    %s\n" % corps)
    return str(p)


def test_transition_interdite_refusee(tmp_path):
    p = cyc("rouge", faux_test(tmp_path, "assert False"))  # aucun cycle commencé : CAUSE d'abord
    assert p.returncode != 0 and not os.path.exists(ETAT)  # (crash KeyError, pas un refus propre : voir rapport)
    cyc("debut", "obj")
    p = cyc("correction", "h")  # CAUSE → VERIFICATION interdit
    assert p.returncode != 0 and "transition interdite" in p.stderr


def test_rouge_qui_passe_deja_refuse(tmp_path):
    cyc("debut", "obj")
    cyc("cause", "f.py:1")
    p = cyc("rouge", faux_test(tmp_path, "assert True"))
    assert p.returncode != 0 and "REFUS" in p.stderr
    assert etat()["etat"] == "TEST_ROUGE"


def test_cycle_complet_termine(tmp_path):
    t = tmp_path / "test_faux.py"
    t.write_text("def test_x():\n    assert False\n")
    assert cyc("debut", "obj", "--classe", "NAN").returncode == 0
    assert cyc("cause", "f.py:1").returncode == 0
    assert cyc("rouge", str(t)).returncode == 0 and etat()["etat"] == "CORRECTION"
    assert cyc("correction", "h | c").returncode == 0
    t.write_text("def test_x():\n    assert True\n")
    assert cyc("verifier", str(t)).returncode == 0
    e = etat()
    assert e["etat"] == "TERMINE" and e["tour"] == 1 and e["classe"] == "NAN"


def test_meme_signature_deux_tours_abandon(tmp_path):
    """Même échec identique aux tours 1 et 2 : abandon (par signature ou, si le budget est de 2 tours, par budget)."""
    t = tmp_path / "test_faux.py"
    t.write_text("def test_x():\n    assert False\n")
    cyc("debut", "obj"); cyc("cause", "c"); cyc("rouge", str(t))
    cyc("correction", "h1"); cyc("verifier", str(t))
    cyc("correction", "h2"); cyc("verifier", str(t))
    assert etat()["etat"] == "ABANDON" and etat()["raison"]


def test_tours_max_lu_dans_le_registre():
    reg = yaml.safe_load(open(os.path.join(RACINE, ".claude", "registre.yaml"), encoding="utf-8"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("cycle_sous_test2", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.tours_max() == int(reg["budgets"]["cycle_correction_tours_max"])


def test_budget_de_tours_epuise_abandon(tmp_path):
    """Échecs de signatures DIFFÉRENTES : seul le budget du registre arrête, avec le bon motif."""
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("cycle_sous_test3", SCRIPT)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    n = m.tours_max()
    # un fichier distinct par tour (évite le cache .pyc) et une assertion différente (la signature = ligne d'assertion)
    cyc("debut", "obj"); cyc("cause", "c")
    cyc("rouge", faux_test(tmp_path, "assert 0 == 1", "test_t0.py"))
    for i in range(n):
        cyc("correction", "h%d" % i)
        cyc("verifier", faux_test(tmp_path, "assert 0 == %d" % (i + 2), "test_t%d.py" % (i + 1)))
    e = etat()
    assert e["etat"] == "ABANDON" and "épuisés" in e["raison"] and e["tour"] == n
