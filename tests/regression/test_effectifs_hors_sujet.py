"""hors_sujet_phrase : groupes de salariés hors effectif total (Kroger, E22, 08/12/2026)."""
import os
import sys

import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RACINE)

from ig.donnees.effectifs_regles import hors_sujet_phrase  # noqa: E402

REJETS = [
    ("Approximately 1,300 associates irrevocably accepted the Voluntary Retirement Offering", 1300),
    ("committing nearly $1 billion to better secure pensions for over 30,000 associates", 30000),
    ("affecting approximately 600 employees, was reduced", 600),
    ("with more than 62,000 employees participating", 62000),
    ("we reduced our workforce by approximately 1,100 employees", 1100),
    ("Approximately 5,000 employees were impacted by", 5000),
    ("approximately 9,300 employees are eligible for", 9300),
]
GARDES = [
    ("reduce its use of natural resources. EMPLOYEES Sara Lee has approximately 145,900 employees worldwide", 145900),
    ("we had approximately 16,800 employees, a reduction of approximately", 16800),
    ("we had approximately 20,500 employees; a reduction of", 20500),
    ("Abbott employed approximately 114,000 people, 69% of whom were", 114000),
    ("As of January 31, 2015, Kroger employed approximately 400,000 full- and part-time employees", 400000),
]


@pytest.mark.parametrize("ph,v", REJETS)
def test_rejet(ph, v):
    assert hors_sujet_phrase(ph, v) is True


@pytest.mark.parametrize("ph,v", GARDES)
def test_garde(ph, v):
    assert hors_sujet_phrase(ph, v) is False


def test_valeur_absente():
    assert hors_sujet_phrase("we had approximately 16,800 employees", 999) is False


def test_phrase_none():
    assert hors_sujet_phrase(None, 1000) is False
