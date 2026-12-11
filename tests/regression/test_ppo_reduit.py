"""PPO réduit (ig/ppo_reduit.py) : poids, départ, non-fuite des blocs exclus, règles de référence, σ_cible.
Panneau SYNTHÉTIQUE uniquement ; aucune donnée réelle, aucune période de test."""
import numpy as np
import pytest
import torch

from ig import ppo_reduit as R
from ig.env import Executeur
from ig.periodes import periode_du_mois

pytestmark = [pytest.mark.regression, pytest.mark.rapide]


@pytest.fixture
def cadre(panneau_synth, cfg_synth):
    p = panneau_synth(M=96, N=30)
    rng = np.random.default_rng(1)
    ctx = rng.normal(size=(p.M, 4)).astype(np.float32)
    ctx[:, 0] = np.abs(ctx[:, 0]) + 0.5            # vol_sp_1m > 0
    p.ctx = ctx
    p.meta["ctx"] = ["vol_sp_1m", "x1", "x2", "x3"]
    note = rng.normal(size=(p.M, p.N)).astype(np.float32)
    sigma = np.abs(rng.normal(size=(p.M, p.N))).astype(np.float32)
    cfg_synth["ppo"].update({"departs_par_iter": 4, "freres": 2, "chaine_mois": 6, "epoques": 1, "minibatch": 16})
    return p, cfg_synth, note, sigma


def _entrainement(p, cfg):
    return [a for a in range(p.M - 1) if periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"]


# 1. poids ------------------------------------------------------------------------------------------------------
def test_poids_m0_indice_m1_softmax(cadre):
    p, cfg, note, _ = cadre
    a = np.array([10, 11, 12])
    dispo, w_idx, n = p.dispo[a], p.w_idx[a].astype(np.float64), note[a].copy()
    n[0, 2] = np.nan
    c = np.array([0.0, 0.1, 0.3])
    w, cc = R.poids(n, w_idx, dispo, np.zeros(3), c)
    attendu = np.where(dispo, w_idx, 0.0)
    attendu = attendu / attendu.sum(1, keepdims=True) * (1 - c)[:, None]
    assert np.allclose(w, attendu, atol=1e-6)
    w1, _ = R.poids(n, w_idx, dispo, np.ones(3), c)
    lg = np.log(np.maximum(w_idx, 1e-12)) + np.nan_to_num(n)
    e = np.where(dispo, np.exp(lg - np.where(dispo, lg, -np.inf).max(1, keepdims=True)), 0.0)
    assert np.allclose(w1, e / e.sum(1, keepdims=True) * (1 - c)[:, None], atol=1e-6)
    for ww in (w, w1):
        assert np.allclose(ww.sum(1) + c, 1.0, atol=1e-6)
        assert (ww[~dispo] == 0).all()
    assert np.array_equal(cc, c)


def test_poids_note_nan_comme_zero(cadre):
    p, _, note, _ = cadre
    a = np.array([20])
    n = note[a].copy()
    n[0, ~p.dispo[20]] = np.nan
    n2 = np.nan_to_num(n)
    w_a, _ = R.poids(n, p.w_idx[a], p.dispo[a], np.array([1.5]), np.zeros(1))
    w_b, _ = R.poids(n2, p.w_idx[a], p.dispo[a], np.array([1.5]), np.zeros(1))
    assert np.isfinite(w_a).all() and np.allclose(w_a, w_b)


# 2. politique au départ -----------------------------------------------------------------------------------------
def test_politique_depart_m1_c_faible(cadre):
    p, cfg, _, sigma = cadre
    pol = R.PolitiqueReduite(6, cfg)
    mu, _ = pol(torch.zeros(3, 6))
    m, c = pol.decoder(mu.detach().numpy())
    cl = float(cfg["portefeuille"]["cash_logit_init"])
    assert np.allclose(m, 1.0, atol=1e-6) if pol.m_max == 2.0 else True
    assert np.allclose(c, pol.c_max / (1 + np.exp(-cl)), atol=1e-6)
    assert (c < 0.01).all()


def test_decoder_sans_liquidites_si_cmax_nul(cadre):
    _, cfg, _, _ = cadre
    pol = R.PolitiqueReduite(6, cfg)
    pol.c_max = 0.0
    _, c = pol.decoder(np.zeros((2, 2)))
    assert (c == 0).all()


# 3. non-fuite ----------------------------------------------------------------------------------------------------
def test_non_fuite_valeurs_nulles_hors_vivant(cadre):
    p, cfg, note, sigma = cadre
    ent = _entrainement(p, cfg)
    exclus = set(ent[20:40])
    pol = R.PolitiqueReduite(R.observation(p, np.array([0]), np.zeros(1), sigma).shape[1], cfg)
    ex = Executeur(p, cfg)
    rng = np.random.default_rng(0)
    for _ in range(5):
        traj, v_fin, groupe = R.collecter(pol, p, cfg, note, sigma, rng, ex, exclus)
        assert not (traj[0]["vivant"] == False).any()          # noqa: E712 (les départs sont tous vivants)
        for t, tr in enumerate(traj):
            assert (tr["v"][~tr["vivant"]] == 0).all()
        assert v_fin.shape == (len(groupe),)


def test_non_fuite_mois_des_pas_vivants(cadre, monkeypatch):
    p, cfg, note, sigma = cadre
    ent = _entrainement(p, cfg)
    exclus = set(ent[20:40])
    mois_pas, departs = [], []
    ex = Executeur(p, cfg)
    reset0, pas0 = ex.reset, ex.pas

    def reset(a):
        departs.extend(int(x) for x in a)
        return reset0(a)

    def pas(etat, w, c):
        mois_pas.append(etat["a"].copy())
        return pas0(etat, w, c)
    ex.reset, ex.pas = reset, pas
    pol = R.PolitiqueReduite(R.observation(p, np.array([0]), np.zeros(1), sigma).shape[1], cfg)
    rng = np.random.default_rng(3)
    cfg["ppo"]["departs_par_iter"] = 12
    for _ in range(4):
        mois_pas.clear()
        traj, v_fin, _g = R.collecter(pol, p, cfg, note, sigma, rng, ex, exclus)
        for t, tr in enumerate(traj):
            for b in np.where(tr["vivant"])[0]:
                a = int(mois_pas[t][b])
                assert a not in exclus
                assert periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
    assert departs and not (set(departs) & exclus)


def test_v_fin_nul_si_chaine_finit_sur_mois_exclu(cadre):
    p, cfg, note, sigma = cadre
    ent = _entrainement(p, cfg)
    cfg["ppo"]["chaine_mois"] = 3
    # tous les mois sauf un seul départ sont exclus, et le départ est suivi de mois exclus
    d = ent[10]
    exclus = set(ent) - {d}
    cfg["ppo"]["departs_par_iter"] = 3
    pol = R.PolitiqueReduite(R.observation(p, np.array([0]), np.zeros(1), sigma).shape[1], cfg)
    traj, v_fin, _ = R.collecter(pol, p, cfg, note, sigma, np.random.default_rng(0), Executeur(p, cfg), exclus)
    assert (v_fin == 0).all()
    assert len(traj) == 1 and traj[0]["vivant"].all()


# 4. entraînement et règles ---------------------------------------------------------------------------------------
def test_entrainer_tourne(cadre):
    p, cfg, note, sigma = cadre
    pol = R.entrainer(p, cfg, note, sigma, graine=0, iterations=3, exclus=set(_entrainement(p, cfg)[20:30]))
    assert isinstance(pol, R.PolitiqueReduite)
    assert all(torch.isfinite(q).all() for q in pol.parameters())


def test_derouler_regles(cadre):
    p, cfg, note, sigma = cadre
    mois = _entrainement(p, cfg)[10:16]
    i = R.derouler(p, cfg, note, sigma, mois, "indice")
    assert all(x["m"] == 0 and x["c"] == 0 for x in i)
    assert all(abs(x["r"]) < 1e-5 for x in i[:1])            # premier pas : poids de l'indice, ni frais ni écart
    s = R.derouler(p, cfg, note, sigma, mois, "scoreur")
    assert all(x["m"] == 1 and x["c"] == 0 for x in s)
    sc = R.sigma_cible(p, cfg, mois)
    v = R.derouler(p, cfg, note, sigma, mois, "volatilite", sig_c=sc)
    for x, a in zip(v, mois):
        assert x["m"] == pytest.approx(min(1.0, sc / max(float(p.ctx[a, 0]), 1e-6)))
        assert x["c"] == 0


def test_derouler_volatilite_contexte_nan(cadre):
    p, cfg, note, sigma = cadre
    mois = _entrainement(p, cfg)[10:14]
    p.ctx[mois[1], 0] = np.nan
    with pytest.raises(AssertionError):
        R.derouler(p, cfg, note, sigma, mois, "volatilite", sig_c=1.0)
    with pytest.raises(AssertionError):
        R.derouler(p, cfg, note, sigma, [mois[0]], "volatilite", sig_c=float("nan"))


def test_derouler_reset_apres_trou(cadre):
    p, cfg, note, sigma = cadre
    mois = [10, 11, 20, 21]
    s = R.derouler(p, cfg, note, sigma, mois, "scoreur")
    seul = R.derouler(p, cfg, note, sigma, [20, 21], "scoreur")
    # après le trou, la chaîne repart des poids de l'indice : identique à une chaîne démarrée en 20
    assert s[2]["r"] == pytest.approx(seul[0]["r"]) and s[3]["r"] == pytest.approx(seul[1]["r"])
    assert s[2]["frais"] == pytest.approx(seul[0]["frais"])


# 5. σ_cible ------------------------------------------------------------------------------------------------------
def test_sigma_cible_mediane(cadre):
    p, cfg, _, _ = cadre
    mois = [5, 9, 12, 30, 31]
    assert R.sigma_cible(p, cfg, mois) == pytest.approx(float(np.median(p.ctx[mois, 0])))
    assert R.sigma_cible(p, cfg, [7]) == pytest.approx(float(p.ctx[7, 0]))


def test_sigma_cible_colonne_absente(cadre):
    p, cfg, _, _ = cadre
    p.meta["ctx"] = ["x0", "x1"]
    with pytest.raises(ValueError):
        R.sigma_cible(p, cfg, [1, 2])
