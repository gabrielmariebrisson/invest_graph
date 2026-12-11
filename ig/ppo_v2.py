"""PPO, deuxième génération (10/12/2026, architecte après les recherches internet + état de l'art local, cyber compris).

Contexte : le PPO réduit (ig/ppo_reduit.py) sur-apprend le régime de sa période et perd contre la RÈGLE FIXE de
volatilité (m = min(1, σ_cible/σ_réalisée)). Ici, toutes les variantes partent de cette règle et n'apprennent qu'une
correction bornée. Variantes (scripts/entrainer_ppo_v2.py) :
- P1 « ancre_norm » : m = m_règle × (1 + 0,3·tanh(x)) ; observation = 4 colonnes de contexte (vol_sp_1m, vix,
  vix_var_1m, dispersion_1m) NORMALISÉES par moyenne/écart-type des mois d'APPRENTISSAGE du pli seulement (aucune fuite),
  + σ moyen du scoreur ; init orthogonale (tronc √2, tête 0,01, valeur 1), log_std −0,7 ; perte d'ancrage β·mean(μ²)
  (μ = 0 ⇔ la règle), L2 vers l'initialisation, entropie, lr linéairement décroissant, 2 époques, mini-lots 128, γ 0,3 ;
- P2 « trois_niveaux » : décision DISCRÈTE {0,7 ; 1 ; 1,3} × m_règle (a priori 80 % sur 1) ; ensemble de graines par
  vote (médiane), retour à la règle si les graines divergent ;
- P3 « cusum » (SANS RL, logique cyber « prudent par défaut, bascule sur alerte ») : m = m_règle × 0,5 tant qu'un CUSUM
  sur la volatilité normalisée (k = 0,5, h = 4, fixés avant) est en alerte ;
- P4 « bruite_perturbe » : P1 + bruit gaussien (σ 0,3) sur l'observation normalisée et volatilité perturbée
  (× exp(N(0 ; 0,2))) pendant l'APPRENTISSAGE seulement (robustesse, randomisation de domaine).
Pas de liquidités (c = 0) ; même exécuteur (spread, ordre minimal) et mêmes avantages (GAE, frères S1) que le PPO.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ig.env import Executeur
from ig.periodes import periode_du_mois
from ig.ppo import avantages
from ig.ppo_reduit import poids

COLONNES = ["vol_sp_1m", "vix", "vix_var_1m", "dispersion_1m"]
NIVEAUX = np.array([0.7, 1.0, 1.3])
LOG2PI = float(np.log(2 * np.pi))


# ------------------------------------------------------------------------------------------------- observation
class Norme:
    """Moyenne et écart-type des colonnes de contexte sur les mois d'APPRENTISSAGE (fixés, jamais mis à jour)."""

    def __init__(self, p, mois, colonnes=COLONNES):
        noms = list(p.meta.get("ctx", []))
        self.k = [noms.index(c) for c in colonnes]
        self.k_vol = noms.index("vol_sp_1m")
        x = p.ctx[np.asarray(list(mois))][:, self.k].astype(np.float64)
        self.mu = np.nanmean(x, 0)
        self.sd = np.maximum(np.nanstd(x, 0), 1e-6)
        v = p.ctx[np.asarray(list(mois)), self.k_vol].astype(np.float64)
        self.sig_c = float(np.nanmedian(v))                    # σ_cible de la règle fixe
        self.vol_mu, self.vol_sd = float(np.nanmean(v)), max(float(np.nanstd(v)), 1e-6)
        self._p = p
        self.cus = {}

    def preparer_cusum(self, mois, k=0.5, h=4.0, continu=False):
        """Indicateurs de rupture CAUSAUX (architecte, 10/12/2026) : CUSUM unilatéral sur la volatilité normalisée,
        calculé mois après mois par SEGMENTS de mois consécutifs de `mois` ; S repart de 0 au début de chaque segment
        (aucune information ne traverse un trou : bloc évalué, purge, stress, validation). Pour chaque mois :
        (S/h plafonné à 3, alerte S > h, mois depuis le début de l'alerte / 12 plafonné à 2)."""
        if not hasattr(self, "cus"):
            self.cus = {}
        # continu (11/12/2026) : S suit TOUS les mois de contexte connus, sans remise à 0 aux trous (le contexte est
        # une donnée de marché publique, causale) ; avant : remis à 0 à chaque bloc → alerte 1 mois sur 85
        # borné au dernier mois demandé (relecteur-code : ne jamais lire le contexte de la période de test)
        fin_ = max(int(x) for x in mois) + 1 if len(list(mois)) else 0
        mois = (sorted(int(a) for a in range(fin_) if np.isfinite(self._p.ctx[a, self.k_vol])) if continu
                else sorted(set(int(x) for x in mois)))
        S, prec, debut = 0.0, None, None
        for a in mois:
            if not continu and (prec is None or a != prec + 1):
                S, debut = 0.0, None
            z = (float(self.ctx_vol(a)) - self.vol_mu) / self.vol_sd
            S = max(0.0, S + z - k)
            alerte = S > h
            debut = (debut if debut is not None else a) if alerte else None
            depuis = (a - debut) / 12.0 if alerte else 0.0
            self.cus[a] = (min(S / h, 3.0), float(alerte), min(depuis, 2.0))
            prec = a

    def obs(self, p, a, sigma, bruit=0.0, rng=None, cusum=False, chef=False):
        a = np.asarray(a)
        # NaN → 0 APRÈS standardisation (= la moyenne de l'apprentissage), pas avant (relecteur-code)
        z = np.nan_to_num((p.ctx[a][:, self.k].astype(np.float64) - self.mu) / self.sd, nan=0.0)
        if bruit and rng is not None:
            z = z + rng.normal(0, bruit, z.shape)
        c = np.array([self.cus.get(int(x), (0.0, 0.0, 0.0)) for x in a]) if (cusum or chef) else None
        if chef:                                           # chef_lineaire : z(vol, vix, dispersion) + S/h + alerte
            return np.concatenate([z[:, [0, 1, 3]], c[:, :2]], 1).astype(np.float32)
        s = np.array([np.nanmean(np.where(p.dispo[x], sigma[x], np.nan)) if np.isfinite(sigma[x]).any() else 0.0
                      for x in a])
        out = [z, np.nan_to_num(s)[:, None]] + ([c] if cusum else [])
        return np.concatenate(out, 1).astype(np.float32)

    def ctx_vol(self, a):
        return self._p.ctx[a, self.k_vol]

    def m_regle(self, p, a, mult=1.0):
        v = p.ctx[np.asarray(a), self.k_vol].astype(np.float64) * mult
        assert np.isfinite(v).all(), "contexte de volatilité manquant"
        return np.minimum(1.0, self.sig_c / np.maximum(v, 1e-6))


# ---------------------------------------------------------------------------------------------------- politiques
def _ortho(m, gain):
    nn.init.orthogonal_(m.weight, gain)
    nn.init.zeros_(m.bias)
    return m


class PolitiqueContinue(nn.Module):
    """P1/P4 : correction continue autour de la règle, m = m_règle × (1 + ecart·tanh(x))."""
    discret = False

    def __init__(self, f_obs, d=32, ecart=0.3, log_std_init=-0.7):  # d = 16 pour « rupture_residuel »
        super().__init__()
        self.ecart = ecart
        self.tronc = nn.Sequential(_ortho(nn.Linear(f_obs, d), 2 ** 0.5), nn.Tanh(),
                                   _ortho(nn.Linear(d, d), 2 ** 0.5), nn.Tanh())
        self.mu = _ortho(nn.Linear(d, 1), 0.01)                # départ : x ≈ 0, la règle
        self.valeur = nn.Sequential(_ortho(nn.Linear(f_obs, d), 2 ** 0.5), nn.Tanh(), _ortho(nn.Linear(d, 1), 1.0))
        self.log_std = nn.Parameter(torch.tensor([log_std_init]))

    def forward(self, obs):
        return self.mu(self.tronc(obs)), self.valeur(obs).squeeze(-1)

    def log_prob(self, mu, x):
        ls = self.log_std.clamp(-3.0, 0.5)
        return (-0.5 * ((x - mu) / ls.exp()) ** 2 - ls - 0.5 * LOG2PI).sum(-1)

    def entropie(self, mu):
        return (0.5 + 0.5 * LOG2PI + self.log_std.clamp(-3.0, 0.5)).sum().expand(mu.shape[0])

    @torch.no_grad()
    def agir(self, obs, deterministe=False):
        mu, v = self(obs)
        x = mu if deterministe else mu + self.log_std.clamp(-3.0, 0.5).exp() * torch.randn_like(mu)
        return x, self.log_prob(mu, x), v

    def decoder(self, x, regle):
        return regle * (1 + self.ecart * np.tanh(np.asarray(x)[:, 0]))


class PolitiqueDiscrete(nn.Module):
    """P2 : trois niveaux {0,7 ; 1 ; 1,3} × m_règle, a priori 80 % sur 1."""
    discret = True

    def __init__(self, f_obs, d=32, prior=0.8):
        super().__init__()
        self.tronc = nn.Sequential(_ortho(nn.Linear(f_obs, d), 2 ** 0.5), nn.Tanh(),
                                   _ortho(nn.Linear(d, d), 2 ** 0.5), nn.Tanh())
        self.mu = _ortho(nn.Linear(d, 3), 0.01)
        q = (1 - prior) / 2
        with torch.no_grad():
            self.mu.bias.copy_(torch.tensor([np.log(q), np.log(prior), np.log(q)], dtype=torch.float32))
        self.valeur = nn.Sequential(_ortho(nn.Linear(f_obs, d), 2 ** 0.5), nn.Tanh(), _ortho(nn.Linear(d, 1), 1.0))

    def forward(self, obs):
        return self.mu(self.tronc(obs)), self.valeur(obs).squeeze(-1)

    def log_prob(self, logits, x):
        return torch.log_softmax(logits, -1).gather(-1, x.long().view(-1, 1)).squeeze(-1)

    def entropie(self, logits):
        lp = torch.log_softmax(logits, -1)
        return -(lp.exp() * lp).sum(-1)

    @torch.no_grad()
    def agir(self, obs, deterministe=False):
        logits, v = self(obs)
        x = logits.argmax(-1) if deterministe else torch.distributions.Categorical(logits=logits).sample()
        x = x.float().view(-1, 1)
        return x, self.log_prob(logits, x), v

    def decoder(self, x, regle):
        return regle * NIVEAUX[np.asarray(x)[:, 0].astype(int)]


class PolitiqueChef(nn.Module):
    """B « chef_lineaire » (cyber hiérarchique, CAGE) : 3 spécialistes FIXES {0,6 ; 1 ; 1,3} × m_règle et un chef
    LINÉAIRE (W 3×5 nul au départ, biais = log(0,1 ; 0,8 ; 0,1)) — 18 paramètres ; évaluation = moyenne du mélange."""
    discret = True
    esperance = True

    def __init__(self, f_obs=5, prior=0.8):
        super().__init__()
        self.mu = nn.Linear(f_obs, 3)
        nn.init.zeros_(self.mu.weight)
        q = (1 - prior) / 2
        with torch.no_grad():
            self.mu.bias.copy_(torch.tensor([np.log(q), np.log(prior), np.log(q)], dtype=torch.float32))
        self.valeur = nn.Sequential(_ortho(nn.Linear(f_obs, 8), 2 ** 0.5), nn.Tanh(), _ortho(nn.Linear(8, 1), 1.0))
        self.niveaux = np.array([0.6, 1.0, 1.3])

    def forward(self, obs):
        return self.mu(obs), self.valeur(obs).squeeze(-1)

    log_prob = PolitiqueDiscrete.log_prob
    entropie = PolitiqueDiscrete.entropie
    agir = PolitiqueDiscrete.agir

    def decoder(self, x, regle):
        return regle * self.niveaux[np.asarray(x)[:, 0].astype(int)]

    @torch.no_grad()
    def m_esperance(self, obs, regle):
        pi = torch.softmax(self(torch.from_numpy(obs))[0], -1).numpy()
        return regle * (pi @ self.niveaux)


class PolitiqueEnsemble(nn.Module):
    """C « ens_abstention » : tronc partagé 8→16→16, 5 têtes linéaires (gain 0,01) avec leur propre log_std ; la tête
    active (self.tete) est choisie par itération et ne part que de SON échantillon bootstrap des mois d'apprentissage ;
    décision = médiane des 5 si ≥ 4 têtes du même côté de la règle, sinon la règle."""
    discret = False

    def __init__(self, f_obs, d=16, n_tetes=5, ecart=0.3, log_std_init=-0.7):
        super().__init__()
        self.ecart, self.tete = ecart, 0
        self.tronc = nn.Sequential(_ortho(nn.Linear(f_obs, d), 2 ** 0.5), nn.Tanh(),
                                   _ortho(nn.Linear(d, d), 2 ** 0.5), nn.Tanh())
        self.tetes = nn.ModuleList([_ortho(nn.Linear(d, 1), 0.01) for _ in range(n_tetes)])
        self.valeur = nn.Sequential(_ortho(nn.Linear(f_obs, d), 2 ** 0.5), nn.Tanh(), _ortho(nn.Linear(d, 1), 1.0))
        self.log_std = nn.Parameter(torch.full((n_tetes,), float(log_std_init)))

    def forward(self, obs):
        return self.tetes[self.tete](self.tronc(obs)), self.valeur(obs).squeeze(-1)

    def _ls(self):
        return self.log_std[self.tete].clamp(-3.0, 0.5)

    def log_prob(self, mu, x):
        ls = self._ls()
        return (-0.5 * ((x - mu) / ls.exp()) ** 2 - ls - 0.5 * LOG2PI).sum(-1)

    def entropie(self, mu):
        return (0.5 + 0.5 * LOG2PI + self._ls()).expand(mu.shape[0])

    @torch.no_grad()
    def agir(self, obs, deterministe=False):
        mu, v = self(obs)
        x = mu if deterministe else mu + self._ls().exp() * torch.randn_like(mu)
        return x, self.log_prob(mu, x), v

    def decoder(self, x, regle):
        return regle * (1 + self.ecart * np.tanh(np.asarray(x)[:, 0]))

    @torch.no_grad()
    def m_vote(self, obs, regle):
        h = self.tronc(torch.from_numpy(obs))
        ms = np.array([float(self.decoder(t(h).numpy(), regle)[0]) for t in self.tetes])
        cote = np.sign(ms - float(regle[0]))
        if max((cote > 0).sum(), (cote < 0).sum()) >= 4:
            return np.array([float(np.median(ms))])
        return np.asarray(regle, float)


def bootstrap_stationnaire(mois, rng, bloc=6):
    """Échantillon des mois d'apprentissage par blocs de longueur géométrique (moyenne `bloc`), même taille."""
    mois = list(mois)
    out = []
    while len(out) < len(mois):
        i = int(rng.integers(len(mois)))
        for k in range(int(rng.geometric(1 / bloc))):
            out.append(mois[(i + k) % len(mois)])
    return out[:len(mois)]


# ---------------------------------------------------------------------------------------------------- apprentissage
def _ok(p, a, cfg, note, exclus):
    return (0 <= a < p.M and a not in exclus and periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
            and np.isfinite(note[a][p.dispo[a]]).any())


def collecter(pol, p, cfg, note, sigma, rng, ex, exclus, norme, V):
    P = cfg["ppo"]
    D = V.get("departs") or [a for a in range(p.M) if _ok(p, a, cfg, note, exclus)]
    K, n = int(P["freres"]), int(P["departs_par_iter"])
    starts = np.repeat(rng.choice(D, n), K)
    groupe = np.repeat(np.arange(n), K)
    etat = ex.reset(starts)
    vivant = np.ones(len(starts), bool)
    traj = []
    cum = np.zeros(len(starts))                            # log-excédent cumulé de chaque chaîne (A+dd)
    pic, pic_prec = cum.copy(), cum.copy()
    for _t in range(int(V.get("chaine_mois", P["chaine_mois"]))):
        a = etat["a"].copy()
        obs = norme.obs(p, a, sigma, V.get("bruit", 0.0), rng, V.get("cusum_obs"), V["type"] == "chef")
        mult = np.exp(rng.normal(0, V["vol_bruit"], len(a))) if V.get("vol_bruit") else 1.0
        x, lp, v = pol.agir(torch.from_numpy(obs))
        m = pol.decoder(x.numpy(), norme.m_regle(p, a, mult))
        w, c = poids(note[a], p.w_idx[a], p.dispo[a], m, np.zeros(len(a)))
        r, info = ex.pas(etat, w, c)
        if V.get("dd"):                                    # A+dd : pénaliser l'AGGRAVATION du drawdown de la chaîne
            cum_prec = cum.copy()
            cum = cum + np.where(vivant, r, 0.0)
            pic = np.maximum(pic, cum)
            dd_av = np.maximum(pic_prec - cum_prec, 0.0)
            dd_ap = pic - cum
            r = r - float(V["dd"]) * np.maximum(dd_ap - dd_av, 0.0)
            pic_prec = pic.copy()
        # protocole STRICT : valeur nulle hors des mois autorisés (comme ig/ppo_reduit)
        traj.append({"obs": obs, "x": x.numpy(), "lp": lp.numpy(), "v": np.where(vivant, v.numpy(), 0.0), "r": r,
                     "vivant": vivant.copy(), "m": m})
        vivant = vivant & np.array([_ok(p, int(b), cfg, note, exclus) for b in etat["a"]])
        if not vivant.any():
            break
    a = np.minimum(etat["a"], p.M - 1)
    with torch.no_grad():
        _, v_fin = pol(torch.from_numpy(norme.obs(p, a, sigma, V.get("bruit", 0.0), rng, V.get("cusum_obs"),
                                                  V["type"] == "chef")))
    ok_fin = np.array([_ok(p, int(b), cfg, note, exclus) for b in etat["a"]])
    return traj, np.where(ok_fin, v_fin.numpy(), 0.0), groupe


def mettre_a_jour(pol, opt, traj, adv, ret, vivant, cfg, rng, V, init):
    P = cfg["ppo"]
    T, B = adv.shape
    idx = [(t, b) for t in range(T) for b in range(B) if vivant[t, b]]
    obs = torch.from_numpy(np.stack([traj[t]["obs"][b] for t, b in idx]))
    x = torch.from_numpy(np.stack([traj[t]["x"][b] for t, b in idx])).float()
    lp_old = torch.from_numpy(np.array([traj[t]["lp"][b] for t, b in idx])).float()
    A = np.array([adv[t, b] for t, b in idx])
    A = torch.from_numpy((A - A.mean()) / (A.std() + 1e-8)).float()
    Rt = torch.from_numpy(np.array([ret[t, b] for t, b in idx])).float()
    clip, kl_c, mb_n = float(P["clip"]), float(P.get("kl_cible") or 1e9), int(V.get("minibatch", 128))
    for _ in range(int(V.get("epoques", 2))):
        ordre = rng.permutation(len(idx))
        for s in range(0, len(idx), mb_n):
            mb = torch.from_numpy(ordre[s:s + mb_n])
            mu, v = pol(obs[mb])
            lp = pol.log_prob(mu, x[mb])
            ratio = torch.exp(lp - lp_old[mb])
            if ((ratio - 1) - (lp - lp_old[mb])).mean().item() > 1.5 * kl_c:
                return
            perte = (-torch.min(ratio * A[mb], ratio.clamp(1 - clip, 1 + clip) * A[mb]).mean()
                     + float(P["coef_valeur"]) * ((v - Rt[mb]) ** 2).mean()
                     - float(V.get("entropie", 1e-3)) * pol.entropie(mu).mean())
            if not pol.discret and V.get("beta"):              # ancrage : μ = 0 ⇔ la règle (TD3+BC)
                perte = perte + float(V["beta"]) * (mu ** 2).mean()
            if V.get("l2"):                                     # L2 vers l'initialisation
                perte = perte + float(V["l2"]) * sum(((q - q0) ** 2).sum() for q, q0 in zip(pol.parameters(), init))
            opt.zero_grad()
            perte.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), float(P["max_grad_norm"]))
            opt.step()


def mois_contexte_avant(p, cfg, debut):
    """Mois de contexte STRICTEMENT antérieurs à `debut`, hors stress et hors validation/test : normalisation et σ_cible
    de la règle calculés sur le passé seul (choix 15, 11/12/2026 : avant, les blocs utilisaient aussi les mois futurs,
    ce qui rendait la règle de référence partiellement clairvoyante — Cederburg et al. 2020)."""
    noms = list(p.meta.get("ctx", []))
    kv = noms.index("vol_sp_1m")
    return [a for a in range(min(int(debut), p.M)) if np.isfinite(p.ctx[a, kv])
            and periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"]


def entrainer(p, cfg, note, sigma, graine, exclus, V, iterations=300, app=None, mois_norme=None):
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    exclus = set(exclus)
    if app is None:
        app = [a for a in range(p.M) if _ok(p, a, cfg, note, exclus)]
    else:
        app = [a for a in app if _ok(p, a, cfg, note, exclus)]
    norme = Norme(p, mois_norme if mois_norme is not None else app)
    norme.preparer_cusum(app, continu=bool(V.get("cusum_continu")))
    f_obs = norme.obs(p, np.array(app[:1]), sigma, cusum=V.get("cusum_obs"), chef=V["type"] == "chef").shape[1]
    d = int(V.get("dim", 32))
    pol = {"discret": lambda: PolitiqueDiscrete(f_obs, d), "chef": lambda: PolitiqueChef(f_obs),
           "ensemble": lambda: PolitiqueEnsemble(f_obs, d)}.get(V["type"], lambda: PolitiqueContinue(f_obs, d))()
    boot = ([bootstrap_stationnaire(app, rng) for _ in pol.tetes] if V["type"] == "ensemble" else None)
    init = [q.detach().clone() for q in pol.parameters()]
    opt = torch.optim.Adam(pol.parameters(), lr=float(V.get("lr", 3e-4)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: max(1.0 - it / max(iterations, 1), 0.05))
    cfg = dict(cfg)
    cfg["ppo"] = dict(cfg["ppo"], gamma_mois=float(V.get("gamma", 0.3)))
    ex = Executeur(p, cfg)
    for _ in range(iterations):
        if boot is not None:                                    # une tête par itération, sur SON bootstrap
            pol.tete = int(rng.integers(len(boot)))
            V = dict(V, departs=boot[pol.tete])
        traj, v_fin, groupe = collecter(pol, p, cfg, note, sigma, rng, ex, exclus, norme, V)
        adv, ret, vivant = avantages(traj, v_fin, groupe, cfg)
        mettre_a_jour(pol, opt, traj, adv, ret, vivant, cfg, rng, V, init)
        sched.step()
    return pol, norme


# ---------------------------------------------------------------------------------------------------- évaluation
@torch.no_grad()
def _decision(pol, obs, mr, mode="defaut"):
    """Décision déterministe : chef = moyenne du mélange (mode « argmax » : niveau le plus probable, la politique
    réellement apprise par tirage — choix 16) ; ensemble = vote des têtes ; sinon action moyenne."""
    if getattr(pol, "esperance", False) and mode == "argmax":
        x, _, _ = pol.agir(torch.from_numpy(obs), deterministe=True)
        return pol.decoder(x.numpy(), mr)
    if getattr(pol, "esperance", False):
        return pol.m_esperance(obs, mr)
    if isinstance(pol, PolitiqueEnsemble):
        return pol.m_vote(obs, mr)
    x, _, _ = pol.agir(torch.from_numpy(obs), deterministe=True)
    return pol.decoder(x.numpy(), mr)


@torch.no_grad()
def derouler(p, cfg, note, sigma, mois, regle, norme, pols=(), seuil_vote=0.15, cusum=(0.5, 4.0), V=None):
    """regle ∈ {ppo (pols[0]), ensemble (médiane de pols, retour à la règle si désaccord), volatilite, cusum,
    scoreur, indice} → séries mensuelles (r = log-excédent net, m)."""
    ex = Executeur(p, cfg)
    V = V or {}
    continu = bool(V.get("cusum_continu"))
    norme.preparer_cusum(mois, continu=continu)                 # continu : tout l'historique ; sinon segment du bloc
    o_kw = {"cusum": V.get("cusum_obs"), "chef": V.get("type") == "chef"}
    out, etat, prec, S = [], None, None, 0.0
    for a in mois:
        if etat is None or a != prec + 1:
            etat, S = ex.reset(np.array([a])), 0.0
        mr = norme.m_regle(p, [a])
        if regle in ("ppo", "ppo_argmax"):
            m = _decision(pols[0], norme.obs(p, [a], sigma, **o_kw), mr, "argmax" if regle == "ppo_argmax" else "defaut")
        elif regle == "ensemble":
            ms = np.array([float(_decision(q, norme.obs(p, [a], sigma, **o_kw), mr)[0]) for q in pols])
            med = float(np.median(ms))
            m = np.array([med if np.std(ms) / max(med, 1e-6) <= seuil_vote else float(mr[0])])
        elif regle == "cusum" and continu:
            m = mr * (0.5 if norme.cus.get(int(a), (0, 0, 0))[1] > 0 else 1.0)
        elif regle == "cusum":
            z = (float(p.ctx[a, norme.k_vol]) - norme.vol_mu) / norme.vol_sd
            S = max(0.0, S + z - cusum[0])                         # CUSUM unilatéral (hausse de volatilité)
            m = mr * (0.5 if S > cusum[1] else 1.0)
        elif regle == "volatilite":
            m = mr
        elif regle == "scoreur":
            m = np.ones(1)
        else:
            m = np.zeros(1)
        w, c = poids(note[[a]], p.w_idx[[a]], p.dispo[[a]], np.asarray(m, float), np.zeros(1))
        r, info = ex.pas(etat, w, c)
        out.append({"a": int(a), "mois": str(p.mois[a]), "r": float(r[0]), "m": float(np.asarray(m)[0]),
                    "frais": float(info["frais"][0])})
        prec = a
    return out
