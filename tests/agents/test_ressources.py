"""scripts/ressources.py : garde-fou mémoire avec MARGE (hystérésis) — bloque sous 1 200 Mo, ne repart qu'au-dessus
de 1 400 Mo (registre), uniquement si une tâche lourde tourne."""
import os
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.unitaire, pytest.mark.rapide]
RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def verdict(swap, lourdes="prédicteur"):
    env = dict(os.environ, IG_SWAP_LIBRE_MO=str(swap), IG_TACHES_LOURDES=lourdes)
    p = subprocess.run([sys.executable, os.path.join(RACINE, "scripts", "ressources.py")], env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return "ok" if p.returncode == 0 else "bloque"


def test_marge_hysteresis():
    suite = [(1500, "ok"), (1250, "ok"), (1100, "bloque"), (1250, "bloque"), (1350, "bloque"), (1450, "ok"),
             (1250, "ok")]
    assert [verdict(s) for s, _ in suite] == [v for _, v in suite]


def test_pas_de_blocage_sans_tache_lourde():
    assert verdict(100, lourdes="") == "ok"


def test_message_explicite_quand_bloque():
    env = dict(os.environ, IG_SWAP_LIBRE_MO="500", IG_TACHES_LOURDES="PPO")
    p = subprocess.run([sys.executable, os.path.join(RACINE, "scripts", "ressources.py")], env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert p.returncode == 2 and "bloqué" in p.stderr and "PPO" in p.stderr and "1400" in p.stderr
