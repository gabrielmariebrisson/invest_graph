"""Ajouts du 11/12/2026 : ig/construction.py, embargo du scoreur, contexte passé du PPO (données synthétiques)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ig import charger_config, construction, ppo_v2, scoreur

pytestmark = pytest.mark.rapide


def _univers(N=40, seed=0):
    r = np.random.default_rng(seed)
    w_idx = r.dirichlet(np.ones(N) * 0.5)
    d = np.ones(N, bool)
    d[[3, 11]] = False
    s = r.normal(size=N)
    return r, w_idx, d, s


# ------------------------------------------------------------------------------------------------ plafonner
def test_plafonner_contraintes():
    r, w_idx, d, s = _univers()
    wi = construction.indice_normalise(w_idx, d)
    w = construction.softmax_indice(s, w_idx, d, 3.0)
    pl = 0.02
    out = construction.plafonner(w, wi, d, pl)
    assert out.sum() == pytest.approx(1.0)
    assert (out >= 0).all()
    assert (out - wi).max() <= pl + 1e-9
    assert (out[~d] == 0).all()
    assert (w - wi).max() > pl            # le plafond est bien actif sur ce cas


def test_plafonner_inactif_si_deja_respecte():
    _, w_idx, d, _ = _univers()
    wi = construction.indice_normalise(w_idx, d)
    assert np.allclose(construction.plafonner(wi, wi, d, 0.02), wi)


def test_plafonner_titres_hors_d_non_touches():
    _, w_idx, d, s = _univers()
    wi = construction.indice_normalise(w_idx, d)
    w = construction.softmax_indice(s, w_idx, d, 3.0)
    w[~d] = 0.0
    out = construction.plafonner(w, wi, d, 0.01)
    assert (out[~d] == 0).all() and (wi[~d] == 0).all()


# ------------------------------------------------------------------------------------------------ construire
def test_softmax_identique_au_scoreur():
    _, w_idx, d, s = _univers()
    ref = scoreur.poids_depuis_notes(torch.tensor(s, dtype=torch.float64), torch.tensor(w_idx, dtype=torch.float64),
                                     torch.tensor(d)).numpy()
    for m in (1.0, 0.5):
        out = construction.construire(s * m, w_idx, d, "softmax", m=1.0)
        assert np.allclose(out, scoreur.poids_depuis_notes(
            torch.tensor(s * m, dtype=torch.float64), torch.tensor(w_idx, dtype=torch.float64),
            torch.tensor(d)).numpy(), atol=1e-9)
    assert np.allclose(construction.construire(s, w_idx, d, "softmax"), ref, atol=1e-9)


def test_softmax_nan_note_traitee_comme_zero_et_hors_d_nul():
    _, w_idx, d, s = _univers()
    s2 = s.copy()
    s2[5] = np.nan
    s3 = s.copy()
    s3[5] = 0.0
    assert np.allclose(construction.construire(s2, w_idx, d), construction.construire(s3, w_idx, d))
    assert (construction.construire(s, w_idx, d)[~d] == 0).all()


def _rendements(M=60, N=40, seed=1):
    return np.random.default_rng(seed).normal(0.01, 0.05, (M, N))


def test_te_atteint_la_cible():
    _, w_idx, d, s = _univers()
    ret = _rendements()
    a = 50
    ris = construction.RisqueActif(ret, a, d)
    wi = construction.indice_normalise(w_idx, d)
    for cible in (0.01, 0.02):
        w = construction.construire(s, w_idx, d, "te", te_cible=cible, risque=ris)
        te = ris.te((w - wi)[d])
        assert w.sum() == pytest.approx(1.0)
        assert te == pytest.approx(cible, rel=0.05)


def test_te_cible_inatteignable_m_egal_4():
    _, w_idx, d, s = _univers()
    ris = construction.RisqueActif(_rendements(), 50, d)
    w = construction.construire(s, w_idx, d, "te", te_cible=50.0, risque=ris)
    assert np.allclose(w, construction.softmax_indice(s, w_idx, d, 4.0))


def test_te_plafond_respecte_le_plafond():
    _, w_idx, d, s = _univers()
    ris = construction.RisqueActif(_rendements(), 50, d)
    wi = construction.indice_normalise(w_idx, d)
    w = construction.construire(s, w_idx, d, "te_plafond", plafond=0.02, te_cible=0.05, risque=ris)
    assert (w - wi).max() <= 0.02 + 1e-9 and w.sum() == pytest.approx(1.0)


def test_risque_actif_exclut_le_mois_a_moins_1():
    _, w_idx, d, _ = _univers()
    ret = _rendements()
    a = 50
    delta = np.random.default_rng(7).normal(0, 0.01, int(d.sum()))
    t0 = construction.RisqueActif(ret, a, d).te(delta)
    ret2 = ret.copy()
    ret2[a - 1:] += np.random.default_rng(9).normal(0, 1.0, ret2[a - 1:].shape)
    assert construction.RisqueActif(ret2, a, d).te(delta) == t0
    ret3 = ret.copy()
    ret3[a - 2] += 1.0                    # le mois a−2, lui, est bien utilisé
    assert construction.RisqueActif(ret3, a, d).te(delta) != t0


def test_risque_actif_debut_sans_historique():
    _, _, d, _ = _univers()
    ris = construction.RisqueActif(_rendements(), 0, d)
    assert np.isfinite(ris.te(np.zeros(int(d.sum()))))


# ------------------------------------------------------------------------------------------------ combiner
def _brut(G=3, M=4, N=12, seed=2):
    r = np.random.default_rng(seed)
    brut = r.normal(size=(G, M, N)).astype(np.float32) * np.array([1, 5, 0.2])[:G, None, None]
    dispo = np.ones((M, N), bool)
    dispo[:, 0] = False
    return brut, dispo


def test_combiner_brut_moyenne_des_notes():
    brut, dispo = _brut()
    note, sig = construction.combiner(brut, dispo, "brut")
    assert np.allclose(note[:, 1:], brut[:, :, 1:].mean(0), atol=1e-6)
    assert np.isnan(note[:, 0]).all()


def test_combiner_zscore_egal_agreger():
    brut, dispo = _brut()
    n1, s1 = construction.combiner(brut, dispo, "zscore")
    n2, s2 = scoreur.agreger(brut, dispo)
    assert np.allclose(n1, n2, equal_nan=True) and np.allclose(s1, s2, equal_nan=True)


# ------------------------------------------------------------------------------------------------ embargo
def _p_mois(M=40, debut="2012-01"):
    return SimpleNamespace(mois=np.array([pd.Period(debut, "M") + i for i in range(M)], dtype=object), M=M)


def _cfg_emb(emb):
    return charger_config(periodes={"premier_mois_attributs": "2011-01", "entrainement_fin": "2030-12",
                                    "stress": ["2010-01", "2010-02"], "validation": ["2031-01", "2031-12"],
                                    "test": ["2032-01", None]},
                          scoreur={"fenetre_mois": 12, "embargo_mois": emb})


def test_embargo_ecarte_le_mois_a_moins_1():
    p, a = _p_mois(), 30
    assert a - 1 not in scoreur.mois_entrainement(p, a, _cfg_emb(1))
    assert max(scoreur.mois_entrainement(p, a, _cfg_emb(1))) == a - 2


def test_embargo_zero_comportement_d_origine():
    p, a = _p_mois(), 30
    idx = scoreur.mois_entrainement(p, a, _cfg_emb(0))
    assert max(idx) == a - 1 and len(idx) == 12
    assert all(b < a for b in idx)


def test_embargo_debut_sans_mois():
    assert scoreur.mois_entrainement(_p_mois(), 0, _cfg_emb(1)) == []


# ------------------------------------------------------------------------------------------------ ppo_v2
def _p_ctx(M=60, seed=3):
    noms = ppo_v2.COLONNES
    ctx = np.random.default_rng(seed).normal(size=(M, len(noms))).astype(np.float32)
    ctx[:3, 0] = np.nan
    p = SimpleNamespace(mois=np.array([pd.Period("2012-01", "M") + i for i in range(M)], dtype=object), M=M,
                        ctx=ctx, meta={"ctx": list(noms)})
    return p


def _cfg_ppo():
    return charger_config(periodes={"premier_mois_attributs": "2011-01", "entrainement_fin": "2030-12",
                                    "stress": ["2013-01", "2013-03"], "validation": ["2031-01", "2031-12"],
                                    "test": ["2032-01", None]})


def test_mois_contexte_avant_strictement_passe():
    p, cfg = _p_ctx(), _cfg_ppo()
    r = ppo_v2.mois_contexte_avant(p, cfg, 30)
    assert r and max(r) < 30
    assert not set(range(0, 3)) & set(r)                    # NaN de vol exclus
    stress = [a for a in range(p.M) if str(p.mois[a] + 1) in ("2013-01", "2013-02", "2013-03")]
    assert not set(stress) & set(r)                         # hors stress
    assert ppo_v2.mois_contexte_avant(p, cfg, 0) == []
    assert max(ppo_v2.mois_contexte_avant(p, cfg, 10 ** 6)) < p.M


def test_cusum_continu_causal():
    p = _p_ctx()
    n = ppo_v2.Norme(p, range(5, 30))
    n.preparer_cusum(range(p.M), continu=True)   # continu, borné au dernier mois demandé (11/12)
    a = 35
    ref = {k: v for k, v in n.cus.items() if k <= a}
    p2 = _p_ctx()
    p2.ctx[a + 1:] += 10.0
    n2 = ppo_v2.Norme(p2, range(5, 30))
    n2.preparer_cusum(range(p2.M), continu=True)
    for k in ref:
        assert n2.cus[k] == ref[k]
    assert n2.cus[a + 3] != n.cus[a + 3]                    # le test est sensible aux mois futurs
    n3 = ppo_v2.Norme(p, range(5, 30))
    n3.preparer_cusum(range(0, a + 1), continu=True)       # jamais au-delà du dernier mois demandé (période de test)
    assert max(n3.cus) <= a
