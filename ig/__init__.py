"""invest_graphe v4 : scoreur supervisé à la AIPM + PPO gestionnaire d'un S&P 500 « amélioré » (plan/09).

Simulation uniquement : aucun ordre réel n'est envoyé.
"""
from __future__ import annotations

import copy
import os

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def chemin(*parties):
    return os.path.join(RACINE, *parties)


def charger_config(path=None, **surcharges):
    import yaml
    path = path or os.environ.get("IG_CONFIG") or chemin("config.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return fusionner(cfg, surcharges)


def fusionner(base, surcharges):
    out = copy.deepcopy(base)
    for k, v in (surcharges or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = fusionner(out[k], v)
        else:
            out[k] = v
    return out

