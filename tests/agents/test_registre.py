"""Cohérence du registre des sous-agents (.claude/registre.yaml) avec les fichiers sources et générés."""
import os
import re
import subprocess
import sys

import pytest
import yaml

pytestmark = [pytest.mark.unitaire, pytest.mark.rapide]

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CL = os.path.join(RACINE, ".claude")


@pytest.fixture(scope="module")
def registre():
    with open(os.path.join(CL, "registre.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def agents(registre):
    return registre["agents"]


def test_registre_se_charge(registre):
    assert isinstance(registre["agents"], dict) and registre["agents"]
    assert int(registre["budgets"]["cycle_correction_tours_max"]) >= 1


def test_fichiers_src_et_agents_existent(registre):
    manque = [n for n in agents(registre)
              if not os.path.isfile(os.path.join(CL, "src", n + ".md"))
              or not os.path.isfile(os.path.join(CL, "agents", n + ".md"))]
    assert not manque, manque


def test_aucun_agent_hors_registre(registre):
    presents = {f[:-3] for f in os.listdir(os.path.join(CL, "agents")) if f.endswith(".md")}
    assert presents - set(agents(registre)) == set()


def test_modele_valide(registre):
    faux = {n: a.get("modele") for n, a in agents(registre).items() if a.get("modele") not in {"haiku", "sonnet", "opus"}}
    assert not faux, faux


def test_agents_lecture_sans_ecriture(registre):
    fautifs = {n: a["outils"] for n, a in agents(registre).items()
               if a.get("acces") == "lecture" and {"Write", "Edit"} & set(a["outils"])}
    assert not fautifs, fautifs
    assert any(a.get("acces") == "lecture" for a in agents(registre).values())  # le test n'est pas vide


def test_blocs_existent(registre):
    manque = [(n, b) for n, a in agents(registre).items() for b in a.get("blocs", [])
              if not os.path.isfile(os.path.join(CL, "src", "_bloc_%s.md" % b))]
    assert not manque, manque


def test_agents_generes_a_jour():
    p = subprocess.run([sys.executable, os.path.join(RACINE, "scripts", "generer_agents.py"), "--verifier"],
                       cwd=RACINE, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


def test_regles_communes_presentes_partout(registre):
    manque = []
    for n in agents(registre):
        with open(os.path.join(CL, "agents", n + ".md"), encoding="utf-8") as f:
            t = f.read()
        if "2023-01" not in t or "QUESTION : " not in t:
            manque.append(n)
    assert not manque, manque


def test_contrat_valide(registre):
    for n, a in agents(registre).items():
        c = a["contrat"]
        assert c["max_lignes"] > 0, n
        for rx in [c.get("premiere_ligne")] + list(c.get("doit_contenir", [])):
            if rx:
                re.compile(rx)  # lève si invalide


def test_cas_limite_registre_incoherent_detecte():
    """Rouge : un faux registre avec un agent d'écriture mal classé « lecture » serait attrapé par la règle."""
    faux = {"x": {"acces": "lecture", "outils": ["Read", "Write"]}}
    assert [n for n, a in faux.items() if a["acces"] == "lecture" and {"Write", "Edit"} & set(a["outils"])] == ["x"]
