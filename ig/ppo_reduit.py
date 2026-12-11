"""PPO RÉDUIT (10/12/2026, architecte + littérature : RL en surcouche à 1-2 décisions, comparé à une règle fixe).

Le scoreur choisit les titres (notes figées) ; le PPO ne décide que DEUX nombres par mois, selon le contexte de marché :
- m ∈ [0, m_max] : amplitude des paris, w ∝ w_indice · exp(m · note)  (m = 0 → l'indice ; m = 1 → le scoreur seul) ;
- c ∈ [0, c_max] : part de liquidités.
Observation : contexte du panneau (p.ctx : volatilité, VIX, taux, conditions financières…), part de liquidités actuelle,
désaccord moyen entre graines du scoreur (σ). Départ : m = 1, c ≈ 0,25 % (sigmoïde de cash_logit_init = −6) et un bruit
d'exploration sur m (log_std_init) — proche du scoreur seul (référence : m = 1, c = 0) sans lui être identique. Même environnement d'exécution (ig/env.Executeur : spread, ordre minimal), mêmes avantages (ig/ppo :
chaînes de 12 mois, GAE, piste S1) que le PPO complet ; politique = petit réseau dense (≈ 10 k paramètres au lieu
d'un GNN), d'où des itérations en secondes.

Protocole contre le sur-apprentissage : `exclus` = mois (indices) interdits aux départs et aux chaînes (bloc tenu à
l'écart pour l'évaluer), et les chaînes ne vivent que sur des mois d'entraînement. Références : `regle_volatilite`
(m = min(1, σ_cible / σ_réalisée), σ_cible = médiane de l'entraînement, fixée AVANT) et le scoreur seul (m = 1, c = 0).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ig.env import Executeur
from ig.periodes import periode_du_mois
from ig.ppo import avantages

LOG2PI = float(np.log(2 * np.pi))


def observation(p, a, c_cur, sigma, colonnes=None):
    """colonnes : noms de contexte gardés (variante « obs_reduite ») ; None = tout le contexte."""
    a = np.asarray(a)
    ctx = np.nan_to_num(p.ctx[a].astype(np.float32))
    if colonnes:
        noms = list(p.meta.get("ctx", []))
        ctx = ctx[:, [noms.index(c) for c in colonnes]]
    s = np.array([np.nanmean(np.where(p.dispo[x], sigma[x], np.nan)) if np.isfinite(sigma[x]).any() else 0.0
                  for x in a], np.float32)
    return np.concatenate([ctx, np.asarray(c_cur, np.float32)[:, None], np.nan_to_num(s)[:, None]], 1)


def poids(note, w_idx, dispo, m, c):
    """m [B], c [B] → poids des actions [B,N] et liquidités [B] (softmax autour de l'indice)."""
    lg = np.where(dispo, np.log(np.maximum(w_idx, 1e-12)) + m[:, None] * np.nan_to_num(note), -np.inf)
    lg = lg - lg.max(1, keepdims=True)
    e = np.where(np.isfinite(lg), np.exp(lg), 0.0)
    w = e / e.sum(1, keepdims=True)
    return w * (1 - c)[:, None], c


class PolitiqueReduite(nn.Module):
    def __init__(self, f_obs, cfg):
        super().__init__()
        R = cfg.get("ppo_reduit", {})
        d = int(R.get("dim", 32))
        self.m_min = float(R.get("m_min", 0.0))
        self.m_max = float(R.get("m_max", 2.0))
        self.c_max = 0.0 if R.get("sans_liquidites") else float(cfg["portefeuille"]["c_max"])
        # « résiduel » : m = m_règle(volatilité) × (1 + ecart · tanh(brut)) — départ = la règle fixe
        self.residuel = bool(R.get("residuel"))
        self.ecart = float(R.get("ecart_residuel", 0.3))
        self.sig_c = None
        self.colonnes = R.get("obs_colonnes") or None     # fixés par entrainer() ; défauts pour un usage direct
        self.k_vol = None
        self.tronc = nn.Sequential(nn.Linear(f_obs, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh())
        self.mu = nn.Linear(d, 2)                      # [brut de m, brut de c]
        nn.init.zeros_(self.mu.weight)
        # départ : m = 1 (le scoreur seul) QUELLES QUE SOIENT les bornes [m_min, m_max] ; c ≈ 0
        q = min(max((1.0 - float(R.get("m_min", 0.0))) / (float(R.get("m_max", 2.0)) - float(R.get("m_min", 0.0))),
                    1e-3), 1 - 1e-3)
        b0 = 0.0 if R.get("residuel") else float(np.log(q / (1 - q)))
        with torch.no_grad():
            self.mu.bias.copy_(torch.tensor([b0, float(cfg["portefeuille"]["cash_logit_init"])]))
        self.valeur = nn.Sequential(nn.Linear(f_obs, d), nn.Tanh(), nn.Linear(d, 1))
        self.log_std = nn.Parameter(torch.full((2,), float(R.get("log_std_init", -1.0))))

    def forward(self, obs):
        return self.mu(self.tronc(obs)), self.valeur(obs).squeeze(-1)

    def log_prob(self, mu, x):
        ls = self.log_std.clamp(-4.0, 0.5)
        return (-0.5 * ((x - mu) / ls.exp()) ** 2 - ls - 0.5 * LOG2PI).sum(-1)

    @torch.no_grad()
    def agir(self, obs, deterministe=False):
        mu, v = self(obs)
        x = mu if deterministe else mu + self.log_std.clamp(-4.0, 0.5).exp() * torch.randn_like(mu)
        return x, self.log_prob(mu, x), v

    def decoder(self, x, vol=None):
        x = np.asarray(x)
        if self.residuel:
            regle = np.minimum(1.0, self.sig_c / np.maximum(np.asarray(vol, float), 1e-6))
            m = regle * (1 + self.ecart * np.tanh(x[:, 0]))
        else:                                          # brut 0 → milieu de [m_min, m_max] (= 1 par défaut)
            m = self.m_min + (self.m_max - self.m_min) / (1 + np.exp(-x[:, 0]))
        c = self.c_max / (1 + np.exp(-x[:, 1])) if self.c_max > 0 else np.zeros(len(x))
        return m, c


def _ok(p, a, cfg, note, exclus):
    return (0 <= a < p.M and a not in exclus and periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
            and np.isfinite(note[a][p.dispo[a]]).any())


def collecter(pol, p, cfg, note, sigma, rng, ex, exclus):
    P = cfg["ppo"]
    D = [a for a in range(p.M) if _ok(p, a, cfg, note, exclus)]
    K = int(P["freres"])
    n = int(P["departs_par_iter"])
    starts = np.repeat(rng.choice(D, n), K)
    groupe = np.repeat(np.arange(n), K)
    etat = ex.reset(starts)
    vivant = np.ones(len(starts), bool)
    traj = []
    for _t in range(int(P["chaine_mois"])):
        a = etat["a"].copy()
        obs = observation(p, a, etat["c"], sigma, pol.colonnes)
        x, lp, v = pol.agir(torch.from_numpy(obs))
        m, c = pol.decoder(x.numpy(), p.ctx[a, pol.k_vol] if pol.k_vol is not None else None)
        w, c = poids(note[a], p.w_idx[a], p.dispo[a], m, c)
        r, info = ex.pas(etat, w, c)
        # protocole STRICT (relecteur-code, 10/12/2026) : la valeur estimée d'un état hors des mois autorisés (bloc
        # exclu, validation) n'entre jamais dans les avantages — une chaîne qui y arrive est traitée comme terminée
        traj.append({"obs": obs, "x": x.numpy(), "lp": lp.numpy(), "v": np.where(vivant, v.numpy(), 0.0), "r": r,
                     "vivant": vivant.copy(), "m": m, "c": c, "frais": info["frais"]})
        vivant = vivant & np.array([_ok(p, int(b), cfg, note, exclus) for b in etat["a"]])
        if not vivant.any():
            break
    a = np.minimum(etat["a"], p.M - 1)
    with torch.no_grad():
        _, v_fin = pol(torch.from_numpy(observation(p, a, etat["c"], sigma, pol.colonnes)))
    ok_fin = np.array([_ok(p, int(x), cfg, note, exclus) for x in etat["a"]])
    return traj, np.where(ok_fin, v_fin.numpy(), 0.0), groupe


def mettre_a_jour(pol, opt, traj, adv, ret, vivant, cfg, rng):
    P = cfg["ppo"]
    T, B = adv.shape
    idx = [(t, b) for t in range(T) for b in range(B) if vivant[t, b]]
    obs = torch.from_numpy(np.stack([traj[t]["obs"][b] for t, b in idx]))
    x = torch.from_numpy(np.stack([traj[t]["x"][b] for t, b in idx])).float()
    lp_old = torch.from_numpy(np.array([traj[t]["lp"][b] for t, b in idx])).float()
    A = np.array([adv[t, b] for t, b in idx])
    A = torch.from_numpy((A - A.mean()) / (A.std() + 1e-8)).float()
    Rt = torch.from_numpy(np.array([ret[t, b] for t, b in idx])).float()
    clip, kl_c = float(P["clip"]), float(P.get("kl_cible") or 1e9)
    for _ in range(int(P["epoques"])):
        ordre = rng.permutation(len(idx))                 # une permutation par époque, découpée en mini-lots
        for s in range(0, len(idx), int(P["minibatch"])):
            mb = torch.from_numpy(ordre[s:s + int(P["minibatch"])])
            mu, v = pol(obs[mb])
            lp = pol.log_prob(mu, x[mb])
            ratio = torch.exp(lp - lp_old[mb])
            if ((ratio - 1) - (lp - lp_old[mb])).mean().item() > 1.5 * kl_c:
                return
            perte = (-torch.min(ratio * A[mb], ratio.clamp(1 - clip, 1 + clip) * A[mb]).mean()
                     + float(P["coef_valeur"]) * ((v - Rt[mb]) ** 2).mean())
            opt.zero_grad()
            perte.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), float(P["max_grad_norm"]))
            opt.step()


def entrainer(p, cfg, note, sigma, graine=0, iterations=None, exclus=(), journal=None):
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    exclus = set(exclus)
    R = cfg.get("ppo_reduit", {})
    colonnes = R.get("obs_colonnes") or None
    pol = PolitiqueReduite(observation(p, np.array([0]), np.zeros(1), sigma, colonnes).shape[1], cfg)
    pol.colonnes = colonnes
    pol.k_vol = list(p.meta.get("ctx", [])).index("vol_sp_1m")
    # σ_cible de la règle (variante résiduelle) : médiane sur les mois d'apprentissage SEULEMENT
    pol.sig_c = sigma_cible(p, cfg, [a for a in range(p.M) if _ok(p, a, cfg, note, exclus)])
    opt = torch.optim.Adam(pol.parameters(), lr=float(R.get("lr", 3e-4)))
    ex = Executeur(p, cfg)
    for it in range(int(iterations or R.get("iterations", 300))):
        traj, v_fin, groupe = collecter(pol, p, cfg, note, sigma, rng, ex, exclus)
        adv, ret, vivant = avantages(traj, v_fin, groupe, cfg)
        mettre_a_jour(pol, opt, traj, adv, ret, vivant, cfg, rng)
        if journal and it % 10 == 0:
            m = np.stack([x["m"] for x in traj])[vivant]
            c = np.stack([x["c"] for x in traj])[vivant]
            journal({"iteration": it, "recompense": float(np.stack([x["r"] for x in traj])[vivant].mean()),
                     "m_moy": float(m.mean()), "c_moy": float(c.mean())})
    return pol


# ---------------------------------------------------------------------------------------------------- évaluation
def sigma_cible(p, cfg, mois):
    """σ_cible de la règle fixe : médiane de la volatilité du S&P sur 1 mois (contexte) des mois d'entraînement donnés."""
    k = list(p.meta.get("ctx", [])).index("vol_sp_1m")
    return float(np.median(p.ctx[list(mois), k]))


@torch.no_grad()
def derouler(p, cfg, note, sigma, mois, regle, pol=None, sig_c=None):
    """Chaîne continue sur les mois `mois` (consécutifs ou non : reset aux poids de l'indice après un trou).
    regle ∈ {"ppo", "volatilite", "scoreur", "indice"} → séries mensuelles (r = log-excédent net, m, c, frais)."""
    ex = Executeur(p, cfg)
    k = list(p.meta.get("ctx", [])).index("vol_sp_1m")
    out, etat, prec = [], None, None
    for a in mois:
        if etat is None or a != prec + 1:
            etat = ex.reset(np.array([a]))
        if regle == "ppo":
            x, _, _ = pol.agir(torch.from_numpy(observation(p, np.array([a]), etat["c"], sigma, pol.colonnes)),
                               deterministe=True)
            m, c = pol.decoder(x.numpy(), p.ctx[[a], k])
        elif regle == "volatilite":
            v_ = float(p.ctx[a, k])
            assert np.isfinite(v_) and np.isfinite(sig_c), "contexte de volatilité manquant au mois %s" % p.mois[a]
            m, c = np.array([min(1.0, sig_c / max(v_, 1e-6))]), np.zeros(1)
        elif regle == "scoreur":
            m, c = np.ones(1), np.zeros(1)
        else:
            m, c = np.zeros(1), np.zeros(1)
        w, c = poids(note[[a]], p.w_idx[[a]], p.dispo[[a]], m, c)
        r, info = ex.pas(etat, w, c)
        out.append({"a": int(a), "mois": str(p.mois[a]), "r": float(r[0]), "m": float(m[0]), "c": float(c[0]),
                    "frais": float(info["frais"][0])})
        prec = a
    return out
