"""Ajouts du 09/12/2026 : rendements des voisins (panneau), perte « rang », portefeuille additif, options d'entraînement."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ig import scoreur
from ig.donnees import panneau as pn

R = len(pn.RELATIONS_ORDRE)
I_CLI = pn.RELATIONS_ORDRE.index("clients")


def _voisins(M=3, N=4, K=3):
    v = -np.ones((M, N, R, K), np.int64)
    w = np.zeros((M, N, R, K), np.float32)
    return v, w


# ---------------------------------------------------------------- 1. rendements_voisins
def test_voisins_moyenne_ponderee():
    v, w = _voisins()
    mom1 = np.array([[0.1, 0.2, 0.4, 0.0]] * 3)
    v[0, 0, I_CLI, :2] = [1, 2]
    w[0, 0, I_CLI, :2] = [1.0, 3.0]
    out = pn.rendements_voisins(v, w, mom1, mom1)
    assert out["voisins_r1_clients"][0, 0] == pytest.approx((0.2 + 3 * 0.4) / 4)
    assert out["voisins_r12_clients"][0, 0] == pytest.approx((0.2 + 3 * 0.4) / 4)


def test_voisins_ignore_moins1_et_nan():
    v, w = _voisins()
    mom1 = np.array([[0.1, 0.2, np.nan, 0.5]] * 3)
    v[0, 0, I_CLI] = [1, 2, -1]
    w[0, 0, I_CLI] = [1.0, 5.0, 9.0]            # le voisin 2 est NaN, le -1 est un vide
    out = pn.rendements_voisins(v, w, mom1, mom1)["voisins_r1_clients"]
    assert out[0, 0] == pytest.approx(0.2)


def test_voisins_aucun_voisin_nan_et_tout_nan():
    v, w = _voisins()
    mom1 = np.array([[0.1, np.nan, np.nan, 0.5]] * 3)
    v[0, 1, I_CLI, 0] = 2
    w[0, 1, I_CLI, 0] = 1.0
    out = pn.rendements_voisins(v, w, mom1, mom1)["voisins_r1_clients"]
    assert np.isnan(out[0, 0])                   # aucun voisin
    assert np.isnan(out[0, 1])                   # seul voisin à rendement NaN
    assert np.isnan(out).all()


def test_voisins_non_fuite_mois_suivant():
    v, w = _voisins(M=3)
    v[:, 0, I_CLI, 0] = 1
    w[:, 0, I_CLI, 0] = 1.0
    mom1 = np.full((3, 4), 0.1)
    mom12 = np.full((3, 4), 0.3)
    ref = pn.rendements_voisins(v, w, mom1, mom12)
    m2, m12b = mom1.copy(), mom12.copy()
    m2[1] = 9.0
    m12b[1] = -9.0
    mod = pn.rendements_voisins(v, w, m2, m12b)
    for c in ref:
        np.testing.assert_array_equal(ref[c][0], mod[c][0])
        np.testing.assert_array_equal(ref[c][2], mod[c][2])
    assert mod["voisins_r1_clients"][1, 0] == 9.0


def test_voisins_poids_nul_ignore():
    v, w = _voisins()
    mom1 = np.array([[0.1, 0.2, 0.4, 0.0]] * 3)
    v[0, 0, I_CLI, :2] = [1, 2]
    w[0, 0, I_CLI, :2] = [0.0, 2.0]
    assert pn.rendements_voisins(v, w, mom1, mom1)["voisins_r1_clients"][0, 0] == pytest.approx(0.4)


# ---------------------------------------------------------------- 2. cible_rangs
def _p_cible(M=2, N=60, seed=0):
    rng = np.random.default_rng(seed)
    p = SimpleNamespace(N=N, ret=rng.normal(0, 0.05, (M, N)).astype(np.float32),
                        dispo=np.ones((M, N), bool), secteur=np.tile(np.arange(N) % 3, (M, 1)))
    return p


def test_cible_rangs_standardisee_et_nan_hors_dispo():
    p = _p_cible()
    p.dispo[0, :7] = False
    c = scoreur.cible_rangs(p, [0, 1], residuelle=False)
    assert np.isnan(c[0, :7]).all()
    v = c[0, 7:]
    assert v.mean() == pytest.approx(0, abs=1e-5) and v.std() == pytest.approx(1, abs=1e-4)
    # monotone en rendement
    o = np.argsort(p.ret[0, 7:])
    assert (np.diff(v[o]) >= 0).all()


def test_cible_rangs_residuelle_invariante_constante_secteur():
    p = _p_cible()
    c0 = scoreur.cible_rangs(p, [0, 1], residuelle=True)
    p.ret[:, p.secteur[0] == 1] += 0.5
    c1 = scoreur.cible_rangs(p, [0, 1], residuelle=True)
    np.testing.assert_allclose(c0, c1, atol=1e-4)
    # sans résiduel, la constante change la cible
    p2 = _p_cible()
    a = scoreur.cible_rangs(p2, [0], residuelle=False)
    p2.ret[:, p2.secteur[0] == 1] += 0.5
    assert not np.allclose(a, scoreur.cible_rangs(p2, [0], residuelle=False), atol=1e-3)


def test_cible_rangs_nan_rendement_et_peu_de_titres():
    p = _p_cible()
    p.ret[0, 3] = np.nan
    c = scoreur.cible_rangs(p, [0])
    assert np.isnan(c[0, 3]) and np.isfinite(np.delete(c[0], 3)).all()
    p.dispo[1, 5:] = False                       # < 10 titres : mois entièrement NaN
    assert np.isnan(scoreur.cible_rangs(p, [1])).all()


# ---------------------------------------------------------------- 3. perte_rang
def _cible_t(M=3, N=40, seed=1):
    return torch.tensor(np.random.default_rng(seed).normal(size=(M, N)), dtype=torch.float32)


def test_perte_rang_notes_egales_et_opposees():
    c = _cible_t()
    m = torch.ones_like(c, dtype=torch.bool)
    assert float(scoreur.perte_rang(c.clone(), c, m)[0]) == pytest.approx(-1, abs=1e-3)
    assert float(scoreur.perte_rang(-c, c, m)[0]) == pytest.approx(1, abs=1e-3)


def test_perte_rang_masque_et_nan_ignores():
    c = _cible_t()
    m = torch.ones_like(c, dtype=torch.bool)
    s = c.clone()
    m[:, :5] = False
    s[:, :5] = 100.0 * torch.randn(3, 5)         # bruit hors masque : sans effet
    assert float(scoreur.perte_rang(s, c, m)[0]) == pytest.approx(-1, abs=1e-3)
    c2 = c.clone()
    c2[:, 10:12] = float("nan")
    s2 = c.clone()
    p, ic = scoreur.perte_rang(s2, c2, torch.ones_like(c, dtype=torch.bool))
    assert torch.isfinite(p) and float(p) == pytest.approx(-1, abs=1e-3)


def test_perte_rang_gradient_fini():
    c = _cible_t()
    c[:, 10:12] = float("nan")
    s = torch.randn_like(c, requires_grad=True)
    p, _ = scoreur.perte_rang(s, c, torch.ones_like(c, dtype=torch.bool))
    p.backward()
    assert torch.isfinite(p) and torch.isfinite(s.grad).all()


def test_perte_rang_mois_vide_gradient_fini():
    c = _cible_t()
    c[1] = float("nan")
    s = torch.randn_like(c, requires_grad=True)
    p, _ = scoreur.perte_rang(s, c, torch.ones_like(c, dtype=torch.bool))
    p.backward()
    assert torch.isfinite(s.grad).all()


# ---------------------------------------------------------------- 4. poids_additifs
def _entrees(N=30, seed=2):
    rng = np.random.default_rng(seed)
    w = rng.random(N)
    w /= w.sum()
    note = rng.normal(size=N)
    dispo = rng.random(N) < 0.8
    return note, w, dispo


@pytest.mark.parametrize("kappa", [0.0, 0.5, 5.0, 100.0])
def test_poids_additifs_somme_positifs_indisponibles_nuls(kappa):
    note, w, dispo = _entrees()
    out = scoreur.poids_additifs(note, w, dispo, kappa)
    assert out.sum() == pytest.approx(1.0) and (out >= 0).all()
    assert (out[~dispo] == 0).all()


def test_poids_additifs_kappa_zero_renormalise_indice():
    note, w, dispo = _entrees()
    out = scoreur.poids_additifs(note, w, dispo, 0.0)
    att = np.where(dispo, w, 0.0)
    np.testing.assert_allclose(out, att / att.sum())


def test_poids_additifs_note_nan_et_peu_de_titres():
    note, w, dispo = _entrees()
    note[np.flatnonzero(dispo)[0]] = np.nan
    out = scoreur.poids_additifs(note, w, dispo, 1.0)
    assert np.isfinite(out).all() and out.sum() == pytest.approx(1.0)
    d2 = np.zeros_like(dispo)
    d2[:2] = True
    out2 = scoreur.poids_additifs(np.ones(len(w)), w, d2, 1.0)
    assert out2.sum() == pytest.approx(1.0) and (out2[~d2] == 0).all()


def test_poids_additifs_note_haute_augmente_le_poids():
    note, w, dispo = _entrees()
    base = scoreur.poids_additifs(note, w, dispo, 0.0)
    out = scoreur.poids_additifs(note, w, dispo, 1.0)
    i = np.flatnonzero(dispo)[np.argmax(note[dispo])]
    assert out[i] > base[i]


# ---------------------------------------------------------------- 5. entrainer
def _cfg(cfg_synth, **S):
    c = copy.deepcopy(cfg_synth)
    c["scoreur"].update(epoques=6, dim=16, **S)
    return c


def _etat(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def test_entrainer_defaut_identique_objectif_ir(panneau_synth, cfg_synth):
    # index_add multi-fils n'est pas déterministe d'un appel à l'autre : un seul fil pour comparer bit à bit
    nb = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _defaut_identique(panneau_synth, cfg_synth)
    finally:
        torch.set_num_threads(nb)


def _defaut_identique(panneau_synth, cfg_synth):
    p = panneau_synth(graine=1)
    idx = list(range(0, 30))
    a = scoreur.entrainer(p, idx, 0, _cfg(cfg_synth))
    b = scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, objectif="ir"))
    sa, sb = _etat(a), _etat(b)
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


@pytest.mark.parametrize("S", [{"objectif": "rang"}, {"objectif": "mixte", "lambda_rang": 0.5},
                               {"objectif": "rang", "cible_residuelle": False}, {"dropout": 0.2},
                               {"objectif": "mixte", "arret_anticipe": 6, "dropout": 0.1}])
def test_entrainer_variantes_tournent(panneau_synth, cfg_synth, S):
    p = panneau_synth(graine=1)
    idx = list(range(0, 40))
    m = scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, **S))
    assert all(torch.isfinite(v).all() for v in m.state_dict().values() if v.is_floating_point())
    s = scoreur.predire(m, p, list(range(40, 50)))
    assert np.isfinite(s[p.dispo[40:50]]).all()


def test_entrainer_rang_differe_de_ir(panneau_synth, cfg_synth):
    p = panneau_synth(graine=1)
    idx = list(range(0, 30))
    a = _etat(scoreur.entrainer(p, idx, 0, _cfg(cfg_synth)))
    b = _etat(scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, objectif="rang")))
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_arret_anticipe_mois_tenus_sont_les_derniers(panneau_synth, cfg_synth, monkeypatch):
    p = panneau_synth(graine=1)
    idx = list(range(10, 50))
    appels = []
    orig = scoreur.cible_rangs

    def espion(p_, i, residuelle=True):
        appels.append(list(i))
        return orig(p_, i, residuelle)
    monkeypatch.setattr(scoreur, "cible_rangs", espion)
    lots = []
    orig_lot = scoreur.lot_numpy
    monkeypatch.setattr(scoreur, "lot_numpy", lambda p_, i, x=None: (lots.append(list(i)), orig_lot(p_, i, x))[1])
    scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, objectif="rang", arret_anticipe=6))
    assert appels[0] == idx[:-6]                 # entraînement : sans les 6 derniers
    assert appels[1] == idx[-6:]                 # mois tenus : les 6 derniers (passés)
    assert max(appels[0]) < min(appels[1]) and max(appels[1]) == idx[-1]
    assert lots == [idx[:-6], idx[-6:]]


def test_arret_anticipe_fenetre_trop_courte_inactif(panneau_synth, cfg_synth, monkeypatch):
    p = panneau_synth(graine=1)
    idx = list(range(0, 15))                     # len <= n + 12 : rien n'est mis de côté
    appels = []
    orig = scoreur.cible_rangs
    monkeypatch.setattr(scoreur, "cible_rangs", lambda p_, i, r=True: (appels.append(list(i)), orig(p_, i, r))[1])
    scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, objectif="rang", arret_anticipe=6))
    assert appels == [idx]


# ================================================================ 6. retour_saison (non commité, 09/12/2026)
def _rs(M=40, N=6, seed=3):
    rng = np.random.default_rng(seed)
    mom1 = rng.normal(0, 0.05, (M, N))
    R_m = rng.normal(0.01, 0.05, (M, N))
    secteur = np.tile(np.array([0, 0, 0, 1, 1, 2]), (M, 1))
    dispo = np.ones((M, N), bool)
    return mom1, R_m, secteur, dispo


def test_retour_saison_retournement_somme_nulle_par_secteur():
    mom1, R_m, sec, dispo = _rs()
    dispo[5, 1] = False
    mom1[7, 4] = np.nan
    out = pn.retour_saison(mom1, R_m, sec, dispo)["retournement_secteur_1m"]
    for a in range(mom1.shape[0]):
        for g in np.unique(sec[a]):
            m_ = sec[a] == g
            v = out[a, m_]
            if np.isfinite(v).any():
                assert np.nansum(v) == pytest.approx(0, abs=1e-12)
    assert np.isnan(out[5, 1]) and np.isnan(out[7, 4])          # indisponible / NaN -> NaN
    assert out[5, 0] == pytest.approx(mom1[5, 0] - mom1[5, [0, 2]].mean())   # le membre indisponible ne compte pas
    assert out[0, 5] == pytest.approx(0)                         # seul de son secteur : résidu nul


def test_retour_saison_saisonnalite_moyenne_meme_mois():
    mom1, R_m, sec, dispo = _rs(M=60)
    s = pn.retour_saison(mom1, R_m, sec, dispo)["saisonnalite_meme_mois"]
    a = 45                                       # mois a + 1 - 12k : 34, 22, 10
    np.testing.assert_allclose(s[a], np.mean([R_m[a + 1 - 12 * k] for k in (1, 2, 3)], axis=0))


def test_retour_saison_saisonnalite_nan_sous_trois_annees():
    mom1, R_m, sec, dispo = _rs(M=60)
    s = pn.retour_saison(mom1, R_m, sec, dispo)["saisonnalite_meme_mois"]
    # a + 1 - 12k >= 0 : 3 années disponibles dès a = 35
    assert np.isnan(s[:35]).all() and np.isfinite(s[35:]).all()
    np.testing.assert_allclose(s[35], np.mean([R_m[0], R_m[12], R_m[24]], axis=0))
    # plus de 10 ans : seules les 10 plus récentes
    mom1, R_m, sec, dispo = _rs(M=200)
    s = pn.retour_saison(mom1, R_m, sec, dispo)["saisonnalite_meme_mois"]
    a = 190
    np.testing.assert_allclose(s[a], np.mean([R_m[a + 1 - 12 * k] for k in range(1, 11)], axis=0))


def test_retour_saison_saisonnalite_nan_par_titre_sous_trois_valeurs():
    mom1, R_m, sec, dispo = _rs(M=60)
    R_m[[24, 12], 2] = np.nan                  # titre 2 : une seule année finie pour a = 35
    s = pn.retour_saison(mom1, R_m, sec, dispo)["saisonnalite_meme_mois"]
    assert np.isnan(s[35, 2]) and np.isfinite(s[35, 3])


def test_retour_saison_non_fuite():
    mom1, R_m, sec, dispo = _rs(M=60)
    ref = pn.retour_saison(mom1, R_m, sec, dispo)
    a = 45
    R2 = R_m.copy()
    R2[a - 10:] += 9.0                          # a' > a - 11
    m2 = mom1.copy()
    m2[a + 1:] += 9.0                           # mom1 des mois > a
    mod = pn.retour_saison(m2, R2, sec, dispo)
    np.testing.assert_array_equal(ref["saisonnalite_meme_mois"][a], mod["saisonnalite_meme_mois"][a])
    np.testing.assert_array_equal(ref["retournement_secteur_1m"][a], mod["retournement_secteur_1m"][a])
    # la valeur du mois a - 11 (= a + 1 - 12) compte bien
    R3 = R_m.copy()
    R3[a - 11] += 1.0
    assert not np.array_equal(ref["saisonnalite_meme_mois"][a], pn.retour_saison(mom1, R3, sec, dispo)["saisonnalite_meme_mois"][a])


def test_retour_saison_declaree_dans_unites_et_groupe():
    from ig.donnees import unites
    for c in pn.COLS_RETOUR_SAISON:
        assert c in unites.U and unites.source(c) == ["cours"]


# ================================================================ 7. scoreur : lissage, horizons, demi-vie, mélange
def test_penalite_lissage_nulle_si_notes_identiques():
    s = torch.randn(1, 10).repeat(4, 1)
    m = torch.ones(4, 10, dtype=torch.bool)
    assert float(scoreur.penalite_lissage(s, m, torch.ones(4))) == pytest.approx(0, abs=1e-8)
    s2 = torch.randn(4, 10)
    assert float(scoreur.penalite_lissage(s2, m, torch.ones(4))) > 0


def test_penalite_lissage_ignore_mois_non_consecutifs_et_un_seul_mois():
    s = torch.randn(4, 10)
    m = torch.ones(4, 10, dtype=torch.bool)
    assert float(scoreur.penalite_lissage(s, m, torch.zeros(4))) == pytest.approx(0, abs=1e-8)
    cons = torch.tensor([0., 1., 0., 0.])        # seule la paire (0,1) compte
    a = scoreur.penalite_lissage(s, m, cons)
    s_b = s.clone()
    s_b[2:] = torch.randn(2, 10)                 # changer les mois 2,3 : sans effet sur la paire (0,1)... hors dénominateur
    b = scoreur.penalite_lissage(s_b, m, cons)
    assert float(a) == pytest.approx(float(b))
    assert float(scoreur.penalite_lissage(s[:1], m[:1], torch.zeros(1))) == 0.0


def test_penalite_lissage_masque():
    s = torch.randn(3, 10)
    m = torch.ones(3, 10, dtype=torch.bool)
    m[1, :5] = False
    s2 = s.clone()
    s2[1, :5] += 50.0
    c = torch.ones(3)
    assert float(scoreur.penalite_lissage(s, m, c)) == pytest.approx(float(scoreur.penalite_lissage(s2, m, c)))


def _p_ret(M=10, N=5, seed=4):
    return SimpleNamespace(M=M, N=N, ret=np.random.default_rng(seed).normal(0.01, 0.05, (M, N)).astype(np.float32))


def test_rendement_horizons_h1_et_cumul_3_mois():
    p = _p_ret()
    idx = [0, 2, 4]
    np.testing.assert_allclose(scoreur.rendement_horizons(p, idx, [1]), p.ret[idx], atol=1e-6)
    out = scoreur.rendement_horizons(p, idx, [3])
    for k, b in enumerate(idx):
        cum = np.prod(1 + p.ret[b:b + 3].astype(np.float64), axis=0) - 1
        np.testing.assert_allclose(out[k], cum / np.sqrt(3), atol=1e-6)
    mix = scoreur.rendement_horizons(p, idx, [1, 3])
    np.testing.assert_allclose(mix, (scoreur.rendement_horizons(p, idx, [1]) + out) / 2, atol=1e-6)


def test_rendement_horizons_nan_au_dela_de_M():
    p = _p_ret(M=10)
    out = scoreur.rendement_horizons(p, [8, 9], [3])
    assert np.isnan(out).all()
    assert np.isfinite(scoreur.rendement_horizons(p, [7], [3])).all()
    assert np.isfinite(scoreur.rendement_horizons(p, [9], [1])).all()


def test_entrainer_horizons_embargo(panneau_synth, cfg_synth, monkeypatch):
    p = panneau_synth(graine=1)
    idx = list(range(0, 30))
    vus = {}
    orig_h, orig_lot = scoreur.rendement_horizons, scoreur.lot_numpy
    monkeypatch.setattr(scoreur, "rendement_horizons", lambda p_, i, h: (vus.setdefault("h", list(i)), orig_h(p_, i, h))[1])
    monkeypatch.setattr(scoreur, "lot_numpy", lambda p_, i, x=None: (vus.setdefault("lot", list(i)), orig_lot(p_, i, x))[1])
    scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, horizons=[1, 3, 6]))
    dans = set(idx)
    for cle in ("h", "lot"):
        assert vus[cle] == vus["h"]
        assert all(b + 5 in dans for b in vus[cle])
        assert vus[cle] == idx[:-5]               # les 5 derniers mois (cible incomplète) sont écartés


def test_entrainer_horizons_vide_ne_change_rien(panneau_synth, cfg_synth, monkeypatch):
    p = panneau_synth(graine=1)
    appels = []
    monkeypatch.setattr(scoreur, "rendement_horizons", lambda *a: appels.append(1))
    scoreur.entrainer(p, list(range(0, 20)), 0, _cfg(cfg_synth, horizons=[]))
    assert appels == []


def test_demi_vie_poids_decroissants_et_perte_ir_sans_poids_identique(panneau_synth, cfg_synth, monkeypatch):
    p = panneau_synth(graine=1)
    idx = list(range(0, 30))
    pris = []
    orig = scoreur.perte_ir
    monkeypatch.setattr(scoreur, "perte_ir", lambda *a, **k: (pris.append(a[7] if len(a) > 7 else k.get("poids_mois")),
                                                              orig(*a, **k))[1])
    scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, demi_vie=6), epoques=1)
    w = pris[0].numpy()
    assert w[-1] == pytest.approx(1.0) and (np.diff(w) > 0).all()     # plus ancien = plus léger
    assert w[-7] == pytest.approx(0.5, rel=1e-5)                      # demi-vie de 6 mois
    pris.clear()
    scoreur.entrainer(p, idx, 0, _cfg(cfg_synth), epoques=1)
    assert pris[0] is None


def test_perte_ir_sans_poids_formule_d_origine():
    rng = np.random.default_rng(5)
    M, N = 12, 20
    s = torch.randn(M, N)
    lot = SimpleNamespace(masque=torch.ones(M, N, dtype=torch.bool))
    ret = torch.tensor(rng.normal(0.01, 0.05, (M, N)), dtype=torch.float32)
    w_idx = torch.full((M, N), 1 / N)
    sp = torch.full((M, N), 0.001)
    cons = torch.ones(M)
    p0, e = scoreur.perte_ir(s, lot, ret, w_idx, sp, cons, 1.0)
    assert float(p0) == pytest.approx(float(-e.mean() / (e.std() + 1e-4)))
    p1, _ = scoreur.perte_ir(s, lot, ret, w_idx, sp, cons, 1.0, poids_mois=torch.ones(M))
    assert float(p1) == pytest.approx(float(p0), rel=0.06)           # poids égaux : écart-type de population vs échantillon


def test_melange_lineaire_zero_identique_et_positif_ajoute_lin_m(panneau_synth, cfg_synth):
    p = panneau_synth(graine=1)
    idx = list(range(0, 20))
    nb = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        a = _etat(scoreur.entrainer(p, idx, 0, _cfg(cfg_synth)))
        b_m = scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, melange_lineaire=0.0))
        b = _etat(b_m)
        c_m = scoreur.entrainer(p, idx, 0, _cfg(cfg_synth, melange_lineaire=0.5))
    finally:
        torch.set_num_threads(nb)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert not any(k.startswith("lin_m") for k in a)
    assert "lin_m.weight" in c_m.state_dict() and "lin_m.bias" in c_m.state_dict()
    s0 = scoreur.predire(b_m, p, [20, 21])
    s1 = scoreur.predire(c_m, p, [20, 21])
    assert np.isfinite(s1[p.dispo[20:22]]).all() and not np.allclose(s0, s1)


# ================================================================ 8. ablation_sources.transformer_notes
def _p_notes(M=8, N=12, seed=6):
    rng = np.random.default_rng(seed)
    w = rng.random((M, N))
    w /= w.sum(1, keepdims=True)
    return SimpleNamespace(M=M, N=N, secteur=np.tile(np.arange(N) % 3, (M, 1)), dispo=rng.random((M, N)) < 0.85,
                           w_idx=w.astype(np.float32))


@pytest.fixture
def tn():
    from scripts.ablation_sources import transformer_notes
    return transformer_notes


def test_transformer_notes_identite(tn):
    p = _p_notes()
    notes = np.random.default_rng(7).normal(size=(5, p.N)).astype(np.float32)
    np.testing.assert_array_equal(tn(p, [0, 1, 2, 3, 4], notes), notes)
    np.testing.assert_array_equal(tn(p, [0, 1, 2, 3, 4], notes, lissage=0.0, neutre=False), notes)


def test_transformer_notes_neutre_moyenne_ponderee_nulle(tn):
    p = _p_notes()
    mois = [0, 1, 2]
    notes = np.random.default_rng(8).normal(size=(3, p.N)).astype(np.float32)
    notes[1, 2] = np.nan
    out = tn(p, mois, notes, neutre=True)
    for k, a in enumerate(mois):
        d = p.dispo[a] & np.isfinite(notes[k])
        for g in np.unique(p.secteur[a][d]):
            m_ = d & (p.secteur[a] == g)
            assert (p.w_idx[a][m_] * out[k, m_]).sum() == pytest.approx(0, abs=1e-6)
    assert np.isnan(out[1, 2])
    np.testing.assert_array_equal(out[~(p.dispo[mois] & np.isfinite(notes))], notes[~(p.dispo[mois] & np.isfinite(notes))])


def test_transformer_notes_lissage_mois_consecutifs_seulement(tn):
    p = _p_notes()
    notes = np.random.default_rng(9).normal(size=(4, p.N)).astype(np.float32)
    mois = [0, 1, 3, 4]                          # trou entre 1 et 3
    out = tn(p, mois, notes, lissage=0.6)
    np.testing.assert_allclose(out[0], notes[0])
    np.testing.assert_allclose(out[1], 0.6 * notes[0] + 0.4 * notes[1], atol=1e-6)
    np.testing.assert_allclose(out[2], notes[2])                           # non consécutif : inchangé
    np.testing.assert_allclose(out[3], 0.6 * notes[2] + 0.4 * notes[3], atol=1e-6)   # sur la note brute du mois 3
    nn_ = notes.copy()
    nn_[1, 0] = np.nan                           # NaN : pas de lissage pour ce titre, pas de propagation
    o2 = tn(p, mois, nn_, lissage=0.6)
    assert np.isnan(o2[1, 0]) and o2[2, 0] == pytest.approx(notes[2, 0])


def test_rendement_horizons_liste_vide():
    assert scoreur.rendement_horizons(_p_ret(), [], [3]).shape == (0, 5)
