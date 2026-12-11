"""PPO du RL gestionnaire (04 §1.2, 05 §1.1), mode B : chaînes de 12 mois, γ mensuel, GAE, bootstrap aux troncatures.

- Départs : mois dont le mois de rendement est un mois d'entraînement, avec une note du scoreur ; reset aux poids
  du S&P. Une chaîne s'arrête (troncature, valeur estimée par bootstrap) dès que le mois suivant n'est plus un mois
  d'entraînement (stress, validation).
- Piste S1 (05 §1.1) : `freres` chaînes partent du même mois et vivent les mêmes rendements ; la récompense de
  chacune est diminuée de la moyenne des AUTRES (moyenne sans soi-même : aucun biais), ce qui retire l'effet
  commun du marché.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ig.env import Executeur
from ig.periodes import periode_du_mois
from ig.politique import Politique, caracteristiques, lot_politique


def departs_possibles(p, cfg, note):
    ok = []
    for a in range(p.M):
        if periode_du_mois(p.mois[a] + 1, cfg) == "entrainement" and np.isfinite(note[a][p.dispo[a]]).any():
            ok.append(a)
    return ok


def _continue(p, a, cfg, note):
    return a < p.M and periode_du_mois(p.mois[a] + 1, cfg) == "entrainement" and np.isfinite(note[a][p.dispo[a]]).any()


def collecter(pol, p, cfg, note, sigma, rng, ex):
    P = cfg["ppo"]
    D = departs_possibles(p, cfg, note)
    K = int(P["freres"])
    starts = np.repeat(rng.choice(D, int(P["departs_par_iter"])), K)
    groupe = np.repeat(np.arange(int(P["departs_par_iter"])), K)
    B, T = len(starts), int(P["chaine_mois"])
    etat = ex.reset(starts)
    vivant = np.ones(B, bool)
    traj = []
    for _t in range(T):
        a = etat["a"].copy()
        noeud, glob = caracteristiques(p, a, etat["w"], etat["c"], note, sigma)
        lot = lot_politique(p, a, noeud)
        delta, z, lp, v = pol.agir(lot, torch.from_numpy(glob))
        w, c = pol.poids(delta.numpy(), z.numpy(), p.w_idx[a], p.dispo[a])
        w_av, c_av = etat["w"].copy(), etat["c"].copy()
        r, info = ex.pas(etat, w, c)
        traj.append({"a": a, "w": w_av, "c": c_av, "delta": delta.numpy(), "z": z.numpy(), "lp": lp.numpy(),
                     "v": v.numpy(), "r": r, "vivant": vivant.copy(), "frais": info["frais"],
                     "rotation": info["rotation"]})
        suite = np.array([_continue(p, x, cfg, note) for x in etat["a"]])
        vivant = vivant & suite
        if not vivant.any():
            break
    # valeur de bootstrap de l'état final de chaque chaîne (troncature)
    a = np.minimum(etat["a"], p.M - 1)
    noeud, glob = caracteristiques(p, a, etat["w"], etat["c"], note, sigma)
    with torch.no_grad():
        _, _, v_fin = pol(lot_politique(p, a, noeud), torch.from_numpy(glob))
    return traj, v_fin.numpy(), groupe


def avantages(traj, v_fin, groupe, cfg):
    P = cfg["ppo"]
    g, lam, k = float(P["gamma_mois"]), float(P["gae_lambda"]), float(P["echelle_recompense"])
    T, B = len(traj), len(traj[0]["r"])
    vivant = np.stack([x["vivant"] for x in traj])
    # chaînes arrêtées : pas hors entraînement, jamais utilisés (masqués)
    R = np.where(vivant, np.nan_to_num(np.stack([x["r"] for x in traj])), 0.0) * k   # [T,B]
    V = np.stack([x["v"] for x in traj])
    # S1 : moyenne des frères (sans soi-même) au même pas
    if int(P["freres"]) > 1:
        for gg in np.unique(groupe):
            m = groupe == gg
            s = (R[:, m] * vivant[:, m]).sum(1, keepdims=True)
            cnt = vivant[:, m].sum(1, keepdims=True)
            R[:, m] = np.where(vivant[:, m], R[:, m] - (s - R[:, m]) / np.maximum(cnt - 1, 1), 0.0)
    adv = np.zeros((T, B))
    dernier = np.zeros(B)
    for t in reversed(range(T)):
        # V(s_{t+1}) : état réellement atteint après le pas t ; si la chaîne s'arrête là (troncature), c'est la
        # valeur de bootstrap ; sinon c'est la valeur du pas suivant
        v_next = V[t + 1] if t + 1 < T else v_fin
        suivant_vivant = vivant[t + 1] if t + 1 < T else np.zeros(B, bool)
        delta = R[t] + g * v_next - V[t]
        dernier = delta + g * lam * dernier * suivant_vivant
        adv[t] = np.where(vivant[t], dernier, 0.0)
    ret = adv + V
    return adv, ret, vivant


def mettre_a_jour(pol, opt, traj, adv, ret, vivant, p, cfg, note, sigma, rng):
    P = cfg["ppo"]
    T, B = adv.shape
    idx = [(t, b) for t in range(T) for b in range(B) if vivant[t, b]]
    A = np.array([adv[t, b] for t, b in idx])
    A = (A - A.mean()) / (A.std() + 1e-8)
    stats = {"perte_pi": [], "perte_v": [], "kl": [], "clip": []}
    # arrêt anticipé (comme Stable-Baselines3) : log π est la somme de ~420 lois, un petit pas sur chaque μ_i
    # déplace beaucoup le ratio ; on arrête la mise à jour dès que la KL estimée dépasse 1,5 × la cible
    kl_cible = P.get("kl_cible")
    arret = False
    n_mb = 0
    for _ in range(int(P["epoques"])):
        if arret:
            break
        ordre = rng.permutation(len(idx))
        for s in range(0, len(ordre), int(P["minibatch"])):
            mb = ordre[s:s + int(P["minibatch"])]
            tt = [idx[i] for i in mb]
            a = np.array([traj[t]["a"][b] for t, b in tt])
            w = np.stack([traj[t]["w"][b] for t, b in tt])
            c = np.array([traj[t]["c"][b] for t, b in tt])
            noeud, glob = caracteristiques(p, a, w, c, note, sigma)
            lot = lot_politique(p, a, noeud)
            mu, mu_c, v = pol(lot, torch.from_numpy(glob))
            delta = torch.from_numpy(np.stack([traj[t]["delta"][b] for t, b in tt])).float()
            z = torch.from_numpy(np.array([traj[t]["z"][b] for t, b in tt])).float()
            lp_old = torch.from_numpy(np.array([traj[t]["lp"][b] for t, b in tt])).float()
            lp = pol.log_prob(mu, mu_c, delta, z, lot.masque)
            ratio = torch.exp(lp - lp_old)
            with torch.no_grad():
                # estimateur de KL(ancienne ‖ nouvelle) positif (Schulman) : (r − 1) − log r
                kl_approx = ((ratio - 1) - (lp - lp_old)).mean().item()
            if kl_cible is not None and kl_approx > 1.5 * float(kl_cible):
                arret = True
                break
            n_mb += 1
            At = torch.from_numpy(A[mb]).float()
            clip = float(P["clip"])
            perte_pi = -torch.min(ratio * At, ratio.clamp(1 - clip, 1 + clip) * At).mean()
            Rt = torch.from_numpy(np.array([ret[t, b] for t, b in tt])).float()
            perte_v = ((v - Rt) ** 2).mean()
            ent = pol.entropie(lot.masque).mean()
            perte = perte_pi + float(P["coef_valeur"]) * perte_v - float(P["entropie"]) * ent
            opt.zero_grad()
            perte.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), float(P["max_grad_norm"]))
            opt.step()
            with torch.no_grad():
                stats["perte_pi"].append(perte_pi.item())
                stats["perte_v"].append(perte_v.item())
                stats["kl"].append(kl_approx)
                stats["clip"].append(((ratio - 1).abs() > clip).float().mean().item())
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
    out.update({"minibatchs": n_mb, "arret_kl": arret})
    return out


def creer_politique(p, cfg, note, sigma):
    noeud, glob = caracteristiques(p, np.array([0]), p.w_idx[[0]].astype(np.float64), np.zeros(1), note, sigma)
    from ig.scoreur import dims_graphe
    return Politique(noeud.shape[-1], glob.shape[-1], cfg, **dims_graphe(p))


def entrainer(p, cfg, note, sigma, graine=0, iterations=None, journal=None):
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    pol = creer_politique(p, cfg, note, sigma)
    opt = torch.optim.Adam(pol.parameters(), lr=float(cfg["ppo"]["lr"]))
    ex = Executeur(p, cfg)
    hist = []
    for it in range(int(iterations if iterations is not None else cfg["ppo"]["iterations"])):
        traj, v_fin, groupe = collecter(pol, p, cfg, note, sigma, rng, ex)
        adv, ret, vivant = avantages(traj, v_fin, groupe, cfg)
        st = mettre_a_jour(pol, opt, traj, adv, ret, vivant, p, cfg, note, sigma, rng)
        R = np.stack([x["r"] for x in traj])
        st.update({"iteration": it, "recompense_moy": float(R[vivant].mean()),
                   "frais_moy": float(np.stack([x["frais"] for x in traj])[vivant].mean()),
                   "rotation_moy": float(np.stack([x["rotation"] for x in traj])[vivant].mean()),
                   "std_delta": float(pol.stds()[0].item()), "transitions": int(vivant.sum())})
        hist.append(st)
        if journal:
            journal(st)
    return pol, hist


@torch.no_grad()
def derouler(pol, p, cfg, note, sigma, a0, n, deterministe=True):
    """Une chaîne continue de n décisions à partir de a0 (reset aux poids du S&P) : séries mensuelles."""
    ex = Executeur(p, cfg)
    etat = ex.reset(np.array([a0]))
    out = []
    for _ in range(n):
        a = etat["a"].copy()
        noeud, glob = caracteristiques(p, a, etat["w"], etat["c"], note, sigma)
        delta, z, _, _ = pol.agir(lot_politique(p, a, noeud), torch.from_numpy(glob), deterministe)
        w, c = pol.poids(delta.numpy(), z.numpy(), p.w_idx[a], p.dispo[a])
        r, info = ex.pas(etat, w, c)
        out.append({"a": int(a[0]), "r": float(r[0]), "rp": float(info["rp"][0]), "bench": float(info["bench"][0]),
                    "frais": float(info["frais"][0]), "rotation": float(info["rotation"][0]),
                    "w": info["w_exec"][0], "c": float(info["c_exec"][0])})
    return out
