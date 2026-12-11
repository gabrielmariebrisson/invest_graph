"""Budgets de temps et de mémoire (panneau SYNTHÉTIQUE uniquement, jamais panneau.npz / scores.npz).

Mesures du 30/11/2026 (Mac 8 Go, entraînement en cours en parallèle donc bruitées) : voir MESURES ci-dessous.
Budgets larges : mémoire = mesure x3, temps = mesure x5.
"""
import os
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import pytest
import torch

from ig import scoreur

pytestmark = pytest.mark.performance
RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

M, N = 120, 200
# MESURES (30/11/2026) : pic Panneau+lot_numpy 12 mois = 2,6 Mo ; entrainer 1 époque (60 mois) = 3,7 à 4,6 s ;
# predire (12 mois) = 0,01 s ; carte_code = 0,85 s / 42 Ko.
BUDGET_MEM_MO = 8.0
BUDGET_ENTRAINER_S = 25.0
BUDGET_PREDIRE_S = 0.5


@pytest.fixture(scope="module")
def panneau(tmp_path_factory):
    from ig.synthetique import panneau_synthetique
    from ig.donnees.panneau import Panneau
    d = tmp_path_factory.mktemp("perf")
    return Panneau(panneau_synthetique(str(d / "panneau.npz"), M=M, N=N))


def _pic_mo(f):
    tracemalloc.start()
    try:
        r = f()
        pic = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return r, pic / 2**20


def test_memoire_panneau_et_lot(tmp_path):
    from ig.synthetique import panneau_synthetique
    from ig.donnees.panneau import Panneau
    path = panneau_synthetique(str(tmp_path / "panneau.npz"), M=M, N=N)

    def charge():
        p = Panneau(path)
        return scoreur.lot_numpy(p, np.arange(12))
    lot, pic = _pic_mo(charge)
    print("pic tracemalloc Panneau + lot_numpy(12 mois) : %.1f Mo" % pic)
    assert lot is not None
    assert pic < BUDGET_MEM_MO, pic


def _entraine_et_predit(panneau, cfg):
    torch.set_num_threads(1)
    idx = list(range(0, 60))
    t0 = time.perf_counter()
    m = scoreur.entrainer(panneau, idx, 0, cfg, epoques=1)
    t_ent = time.perf_counter() - t0
    t0 = time.perf_counter()
    s = scoreur.predire(m, panneau, list(range(60, 72)))
    return s, t_ent, time.perf_counter() - t0


def test_temps_entrainer_une_epoque_et_predire(panneau, cfg_synth):
    s, t_ent, t_pred = _entraine_et_predit(panneau, cfg_synth)
    print("entrainer 1 epoque : %.2f s ; predire : %.2f s" % (t_ent, t_pred))
    assert s.shape == (12, N)
    assert t_ent < BUDGET_ENTRAINER_S, t_ent
    assert t_pred < BUDGET_PREDIRE_S, t_pred


# --- 3. contrôle non_finis (scripts/controles_apres_reconstruction.py, correction du 30/11) -------------------
def _non_finis_tranches(x, pas=24):
    """Copie de la logique du script (il s'exécute à l'import, on ne l'importe pas)."""
    return int(sum((~np.isfinite(x[i:i + pas])).sum() for i in range(0, x.shape[0], pas)))


def _non_finis_copie(x):
    return int((~np.isfinite(x.astype(np.float32))).sum())


@pytest.mark.lent
def test_non_finis_par_tranches_equivaut_et_economise():
    rng = np.random.default_rng(0)
    x = rng.random((480, 200, 262), dtype=np.float32).astype(np.float16)  # ~25 M valeurs, ~50 Mo
    assert x.nbytes > 45 * 2**20
    x[3, 5, 7] = np.nan
    x[100, 1, 1] = np.inf
    x[479, 199, 261] = -np.inf
    a, pic_t = _pic_mo(lambda: _non_finis_tranches(x))
    b, pic_c = _pic_mo(lambda: _non_finis_copie(x))
    print("non_finis : tranches %.1f Mo, copie float32 %.1f Mo" % (pic_t, pic_c))
    assert a == b == 3
    assert pic_t < pic_c / 4, (pic_t, pic_c)
    assert pic_c > 90  # la copie float32 vaut bien 2x la matrice : le test discrimine


def test_non_finis_cas_limites():
    assert _non_finis_tranches(np.zeros((0, 3), np.float16)) == 0
    assert _non_finis_tranches(np.full((25, 2), np.nan, np.float16)) == 50  # tranche finale partielle


# --- 4. carte du code --------------------------------------------------------------------------------------
def test_carte_code_rapide_et_compacte():
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "scripts/carte_code.py", "ig", "scripts"], cwd=RACINE,
                       capture_output=True, text=True, timeout=60)
    dt = time.perf_counter() - t0
    ko = len(r.stdout.encode()) / 1024
    print("carte_code : %.2f s, %.1f Ko" % (dt, ko))
    assert r.returncode == 0, r.stderr[-300:]
    assert dt < 5, dt
    assert ko < 100, ko
