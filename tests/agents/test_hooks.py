"""Hooks .claude/hooks/*.sh : verifier_python.sh (syntaxe, noms indéfinis) et journal_agents.sh (ligne JSON valide)."""
import json
import os
import subprocess

import pytest

pytestmark = [pytest.mark.unitaire, pytest.mark.rapide]

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOOKS = os.path.join(RACINE, ".claude", "hooks")
JOURNAL = os.path.join(RACINE, "resultats", "verification", "journal_agents.jsonl")


def verifier(chemin):
    return subprocess.run(["sh", os.path.join(HOOKS, "verifier_python.sh")],
                          input=json.dumps({"tool_input": {"file_path": str(chemin)}}),
                          capture_output=True, text=True, timeout=60)


def test_py_valide(tmp_path):
    f = tmp_path / "ok.py"
    f.write_text("import os\nx = os.sep\n")
    assert verifier(f).returncode == 0


def test_erreur_de_syntaxe(tmp_path):
    f = tmp_path / "ko.py"
    f.write_text("def f(:\n    pass\n")
    p = verifier(f)
    assert p.returncode == 2 and "syntaxe" in p.stderr


def test_nom_indefini(tmp_path):
    f = tmp_path / "nd.py"
    f.write_text("def f():\n    return variable_inconnue\n")
    p = verifier(f)
    assert p.returncode == 2 and "indéfini" in p.stderr


def test_fichier_md_et_fichier_absent_ignores(tmp_path):
    f = tmp_path / "x.md"
    f.write_text("def f(:\n")
    assert verifier(f).returncode == 0
    assert verifier(tmp_path / "absent.py").returncode == 0


def test_journal_agents_ecrit_une_ligne_json():
    JOURNAL = os.path.join(os.environ["IG_VERIF_DIR"], "journal_agents.jsonl")
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    existait = os.path.exists(JOURNAL)
    sauve = open(JOURNAL, "rb").read() if existait else b""
    try:
        entree = {"tool_input": {"subagent_type": "testeur", "model": "haiku", "description": "t"},
                  "tool_response": {"status": "completed", "agentId": "abc"}}
        p = subprocess.run(["sh", os.path.join(HOOKS, "journal_agents.sh")], input=json.dumps(entree),
                           capture_output=True, text=True, timeout=30)
        assert p.returncode == 0
        nouveau = open(JOURNAL, "rb").read()[len(sauve):].decode("utf-8")
        lignes = [x for x in nouveau.splitlines() if x.strip()]
        assert len(lignes) == 1
        d = json.loads(lignes[0])
        assert d["evenement"] == "lancement" and d["agent"] == "testeur" and d["modele"] == "haiku"
        assert d["agent_id"] == "abc" and d["quand"].endswith("Z")
    finally:
        if existait:
            open(JOURNAL, "wb").write(sauve)
        elif os.path.exists(JOURNAL):
            os.remove(JOURNAL)
