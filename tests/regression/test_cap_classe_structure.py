"""Régression ECHELLE : capitalisation de classe après réorganisation (WBD 2022-12 : 4,74 Md$ au lieu de 23).

Lit le panneau ACTUEL (mmap), sans le reconstruire ni toucher à la période de test (mois <= 2023-05).
"""
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

RACINE = Path(__file__).resolve().parents[2]
NPZ = RACINE / "donnees" / "derive" / "panneau.npz"
META = RACINE / "donnees" / "derive" / "panneau_meta.json"

if not (NPZ.exists() and META.exists()):
    pytest.skip("panneau absent", allow_module_level=True)


@pytest.fixture(scope="module")
def pan():
    meta = json.loads(META.read_text())
    z = np.load(NPZ, mmap_mode="r")
    return z["cap"], z["cap_firme"], list(meta["tickers"]), list(meta["mois"])


def _serie(pan, tk, m0, m1):
    cap, firme, tickers, mois = pan
    i = tickers.index(tk)
    a, b = mois.index(m0), mois.index(m1)
    return mois[a:b + 1], np.asarray(cap[a:b + 1, i], float), np.asarray(firme[a:b + 1, i], float)


def _orient(pan):
    cap, _, tickers, mois = pan
    return cap.shape == (len(mois), len(tickers))


def test_orientation(pan):
    assert _orient(pan), "cap doit être (mois, tickers)"


def test_wbd_2022_12_cap_plausible(pan):
    _, c, _ = _serie(pan, "T:WBD", "2022-12", "2022-12")
    v = c[0] / 1e9 if c[0] > 1e6 else c[0]  # tolère Md$ ou $
    assert 15 <= v <= 35, f"cap WBD 2022-12 = {c[0]} (vrai ~23 Md$)"


def test_wbd_2023_03_cap_vs_firme(pan):
    _, c, f = _serie(pan, "T:WBD", "2023-03", "2023-03")
    assert c[0] >= 0.8 * f[0], f"cap/cap_firme = {c[0] / f[0]:.2f}"


def test_wbd_rapport_classe_fusion(pan):
    mois, c, f = _serie(pan, "T:WBD", "2022-08", "2023-05")
    r = c / f
    mauvais = [(m, round(float(x), 2)) for m, x in zip(mois, r) if not x >= 0.8]
    assert not mauvais, f"cap/cap_firme < 0,8 : {mauvais}"


@pytest.mark.parametrize("tk", ["EL", "BF-B", "T:DISH"])
def test_temoin_vraies_multi_classes(pan, tk):
    cap, firme, tickers, mois = pan
    if tk not in tickers:
        pytest.skip(f"{tk} absent")
    _, c, f = _serie(pan, tk, "2018-01", "2022-12")
    ok = (f > 0) & np.isfinite(c) & (c > 0)
    assert ok.any(), "aucune donnée"
    assert (c[ok] / f[ok] < 0.9).any(), f"{tk} : plus aucune part de classe < 0,9"
