"""scripts/verifier_contrat.py : fonction controler() puis hook de bout en bout (journal et essais hors resultats/)."""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.unitaire, pytest.mark.rapide]

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(RACINE, "scripts", "verifier_contrat.py")
VERIF = os.path.join(RACINE, "resultats", "verification")
JOURNAL_REEL = os.path.join(VERIF, "journal_agents.jsonl")
ESSAIS_REEL = os.path.join(VERIF, ".contrats_essais.json")
TABLEAU_REEL = os.path.join(VERIF, "tableau_partage.jsonl")
GARDIEN = {"max_lignes": 5, "premiere_ligne": r"^(VERROU OK|RISQUE|QUESTION :)", "doit_contenir": []}


@pytest.fixture
def mod(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("verifier_contrat_sous_test", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "JOURNAL", str(tmp_path / "journal.jsonl"))
    monkeypatch.setattr(m, "ESSAIS", str(tmp_path / "essais.json"))
    return m


def test_reponse_conforme(mod):
    assert mod.controler("VERROU OK\nrien à signaler\nconfiance : haute — test", GARDIEN) == []


def test_trop_de_lignes(mod):
    f = mod.controler("VERROU OK\n" + "\n".join("l%d" % i for i in range(10)) + "\nconfiance : haute — test", GARDIEN)
    assert len(f) == 1 and "lignes" in f[0]


def test_premiere_ligne_non_conforme(mod):
    f = mod.controler("Tout va bien\nVERROU OK\nconfiance : haute — test", GARDIEN)
    assert len(f) == 1 and "1re ligne" in f[0]


def test_doit_contenir_absent(mod):
    f = mod.controler("verdict : non\nconfiance : haute — test", {"max_lignes": 5, "doit_contenir": ["(3 meilleurs mois|QUESTION :)"]})
    assert len(f) == 1 and "doit contenir" in f[0]
    assert mod.controler("3 meilleurs mois : x\nconfiance : haute — test", {"max_lignes": 5, "doit_contenir": ["(3 meilleurs mois|QUESTION :)"]}) == []


def test_reponse_vide_ou_none(mod):
    assert mod.controler("", GARDIEN) == ["réponse vide"]
    assert mod.controler("  \n \n", GARDIEN) == ["réponse vide"]
    assert mod.controler(None, GARDIEN) == ["réponse vide"]


def test_question_toujours_acceptee(mod):
    assert mod.controler("QUESTION : quel fichier ?", {"max_lignes": 1, "premiere_ligne": "^zzz",
                                                      "doit_contenir": ["absent"]}) == []


def test_question_multiligne_n_est_pas_exemptee(mod):
    assert mod.controler("QUESTION : a ?\nb\nc", {"max_lignes": 2}) != []


# --- bout en bout (subprocess) : le script écrit dans resultats/verification/, qu'on sauvegarde puis restaure ---------
@pytest.fixture
def isole():
    os.makedirs(VERIF, exist_ok=True)
    sauve = open(JOURNAL_REEL, "rb").read() if os.path.exists(JOURNAL_REEL) else None
    sauve_essais = open(ESSAIS_REEL, "rb").read() if os.path.exists(ESSAIS_REEL) else None
    sauve_tableau = open(TABLEAU_REEL, "rb").read() if os.path.exists(TABLEAU_REEL) else None
    if os.path.exists(ESSAIS_REEL):
        os.remove(ESSAIS_REEL)
    yield
    if sauve is None:
        if os.path.exists(JOURNAL_REEL):
            os.remove(JOURNAL_REEL)
    else:
        open(JOURNAL_REEL, "wb").write(sauve)
    if sauve_tableau is None:
        if os.path.exists(TABLEAU_REEL):
            os.remove(TABLEAU_REEL)
    else:
        open(TABLEAU_REEL, "wb").write(sauve_tableau)
    if sauve_essais is None:
        if os.path.exists(ESSAIS_REEL):
            os.remove(ESSAIS_REEL)
    else:
        open(ESSAIS_REEL, "wb").write(sauve_essais)


def lancer(entree):
    return subprocess.run([sys.executable, SCRIPT], input=json.dumps(entree), capture_output=True, text=True, cwd=RACINE)


def test_bout_en_bout_un_seul_blocage_par_agent(isole):
    e = {"agent_type": "verificateur-echantillon", "agent_id": "test-xyz-1", "tool_input": {"message": "Bonjour\njustes : 5 / 5"}}
    p1 = lancer(e)
    assert p1.returncode == 2 and "verificateur-echantillon" in p1.stderr and "1re ligne" in p1.stderr
    assert lancer(e).returncode == 0
    # un autre agent_id est de nouveau bloqué (garde par agent, pas globale)
    assert lancer({**e, "agent_id": "test-xyz-2"}).returncode == 2


def test_bout_en_bout_conforme_passe(isole):
    e = {"agent_type": "verificateur-echantillon", "agent_id": "test-ok", "tool_input": {"message": "justes : 5 / 5\nconfiance : haute — test"}}
    assert lancer(e).returncode == 0


def test_bout_en_bout_agent_integre_et_type_absent(isole):
    assert lancer({"agent_type": "Explore", "tool_input": {"message": ""}}).returncode == 0
    assert lancer({"tool_input": {"message": ""}}).returncode == 0


def test_bout_en_bout_entree_non_json(isole):
    p = subprocess.run([sys.executable, SCRIPT], input="pas du json", capture_output=True, text=True, cwd=RACINE)
    assert p.returncode == 0


def test_confiance_obligatoire(mod):
    """Rouge : un rapport sans ligne de confiance est refusé ; la ligne ne compte pas dans le plafond."""
    f = mod.controler("VERROU OK\nrien", GARDIEN)
    assert len(f) == 1 and "confiance" in f[0]
    assert mod.controler("VERROU OK\n" + "\n".join("l%d" % i for i in range(4)) + "\nconfiance : basse — x", GARDIEN) == []
