"""Découpage mensuel et verrou de la période de test (CLAUDE.md, plan/06 §2, DEC-02, DEC-34).

Convention : un « mois de rendement » m est le mois tenu après la décision prise à la fin de m − 1. Les périodes
portent sur les mois de rendement : une décision n'appartient à l'entraînement que si le mois qu'elle rapporte y est.

Verrou : par défaut, AUCUN rendement postérieur à la fin de la validation n'est chargé. Ouvrir le test exige
`ouvrir_test(raison)`, qui écrit une ligne dans resultats/journal_test.jsonl, et ne se fait que sur demande explicite
de l'utilisateur.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd

from ig import chemin

_TEST_OUVERT = {"etat": False}


def mois(x):
    return pd.Period(x, freq="M")


def fin_autorisee(cfg):
    """Dernier mois de rendement lisible : fin de la validation, sauf test ouvert."""
    if _TEST_OUVERT["etat"]:
        return None
    return mois(cfg["periodes"]["validation"][1])


def ouvrir_test(cfg, raison, empreinte_config="", decision=None, script=None):
    """À n'appeler QUE sur demande explicite de l'utilisateur : journalisé dans resultats/journal_test.jsonl.

    `decision` = la demande de l'utilisateur, citée avec sa date (ex. « utilisateur, 05/12/2026 : « évalue sur le test » ») :
    obligatoire. Mêmes champs que les autres lignes du journal (script, usage, decision), vérifiés par
    tests/securite/test_regles.py (30/11/2026 : l'ancienne version écrivait quand/raison/config seulement)."""
    if not decision or not str(decision).strip():
        raise PermissionError("période de test : décision explicite de l'utilisateur requise (paramètre decision)")
    import sys
    os.makedirs(chemin("resultats"), exist_ok=True)
    with open(chemin("resultats", "journal_test.jsonl"), "a") as f:
        f.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(),
                            "script": script or os.path.basename(sys.argv[0] or "inconnu"), "usage": raison,
                            "decision": str(decision), "config": empreinte_config}, ensure_ascii=False) + "\n")
    _TEST_OUVERT["etat"] = True


def periode_du_mois(m, cfg):
    """Mois de rendement → 'entrainement' | 'stress' | 'validation' | 'test' | None (avant les attributs)."""
    P = cfg["periodes"]
    m = mois(m)
    if m < mois(P["premier_mois_attributs"]) + 1:
        return None
    s0, s1 = mois(P["stress"][0]), mois(P["stress"][1])
    if s0 <= m <= s1:
        return "stress"
    if m <= mois(P["entrainement_fin"]):
        return "entrainement"
    v0, v1 = mois(P["validation"][0]), mois(P["validation"][1])
    if v0 <= m <= v1:
        return "validation"
    return "test"


def verifier_lecture(m, cfg):
    fa = fin_autorisee(cfg)
    if fa is not None and mois(m) > fa:
        raise PermissionError("rendement de %s demandé : période de test verrouillée (CLAUDE.md)" % m)
