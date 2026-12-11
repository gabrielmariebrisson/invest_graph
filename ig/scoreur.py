"""T-12 : scoreur supervisé à la AIPM sur le graphe (04 §1.1, 09 §9.1, DEC-46).

Note s_i : écart de log-poids à l'indice. Portefeuille construit à partir des notes, uniquement acheteur et centré sur
l'indice : w = softmax(log w^S&P + s). Objectif (« ir ») : maximiser le ratio moyenne / écart-type, sur la fenêtre,
du rendement excédentaire de ce portefeuille sur l'indice reconstitué, APRÈS frais (spread × rotation entre deux mois
consécutifs). Le gradient passe directement par les rendements réalisés (piste S2).

Walk-forward (DEC-24) : pour la décision de fin de mois a, entraînement sur les mois b dont le mois de rendement
(b + 1) est un mois d'ENTRAÎNEMENT (hors stress) et ≤ mois a ; fenêtre glissante de 60 mois (croissante dès 36).
Après `geler_apres`, le dernier modèle est gelé : aucune donnée de validation ni de test n'entre dans l'entraînement.
10 graines → note = moyenne des z-scores, σ = dispersion entre graines.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from ig import chemin
from ig.periodes import periode_du_mois, mois as _mois
from ig.reseau import EncodeurGraphe, Lot
from ig.fenetres import cible_rangs, mois_entrainement  # noqa: F401  (sans torch : témoins LightGBM)

S_MAX = 3.0


class Scoreur(nn.Module):
    def __init__(self, f_in, d=64, gnn=True, attention=True, blocs=1, lineaire=False, n_groupes=1, n_relations=1,
                 n_attr_aretes=0, annexes_dims=(), dropout=0.0, melange_lineaire=0.0, liens_scalaires=False):
        super().__init__()
        # « liens scalaires » (11/12/2026 ; AIPM §4.5.4, A = I + Σ b_k L_k) : la note finale ajoute, pour chaque type de
        # lien k, b_k × la moyenne pondérée des notes des voisins disponibles ; un SCALAIRE appris par relation (init 0
        # → modèle d'origine), au lieu des messages de dimension d du GNN (22 canaux × 32)
        self.liens = bool(liens_scalaires)
        if self.liens:
            self.b_liens = nn.Parameter(torch.zeros(max(int(n_relations), 1)))
        self.lineaire = lineaire
        # variante « d32_lin50 » (recherche du 09/12/2026) : note = (1 − α)·réseau + α·linéaire ; α = 0 → d'origine
        self.alpha_lin = float(melange_lineaire)
        if self.alpha_lin > 0 and not lineaire:
            self.lin_m = nn.Linear(f_in, 1)
        if lineaire:
            self.lin = nn.Linear(f_in, 1)
        else:
            self.enc = EncodeurGraphe(f_in, d, gnn=gnn, attention=attention, blocs=blocs, n_groupes=n_groupes,
                                      n_relations=n_relations, n_attr_aretes=n_attr_aretes,
                                      annexes_dims=annexes_dims, dropout=dropout)
            self.tete = nn.Linear(d, 1)

    def forward(self, lot: Lot):
        s = self.lin(lot.x) if self.lineaire else self.tete(self.enc(lot))
        if self.alpha_lin > 0 and not self.lineaire:
            s = (1 - self.alpha_lin) * s + self.alpha_lin * self.lin_m(lot.x)
        s = s.squeeze(-1)
        if self.liens:
            from ig.reseau import message_voisins, relations_de
            base = s
            for k, (v, pw, _) in enumerate(relations_de(lot.voisins, lot.poids_v)):
                if k < len(self.b_liens):
                    s = s + self.b_liens[k] * message_voisins(base.unsqueeze(-1), v, pw, lot.masque)[0].squeeze(-1)
        s = S_MAX * torch.tanh(s / S_MAX)
        return s * lot.masque



def _sources_exclues():
    """Variante d'entraînement sans certaines sources (config.yaml → entrainement_variantes, audit D2)."""
    from ig import charger_config
    return charger_config().get("entrainement_variantes", {}).get("sources_exclues") or []

def dims_graphe(p):
    """Nombre de types de groupes et de relations du panneau (compatible avec l'ancien format)."""
    return {"n_groupes": p.secteur.shape[-1] if p.secteur.ndim == 3 else 1,
            "n_relations": p.voisins.shape[2] if p.voisins.ndim == 4 else 1,
            "n_attr_aretes": p.attr_v.shape[-1] if hasattr(p, "attr_v") else 0,
            "annexes_dims": tuple(getattr(p, "Z_" + t).shape[-1] for t in TYPES_ANNEXES if hasattr(p, "Z_" + t))}


TYPES_ANNEXES = ("secteur", "facteur", "theme", "fonds", "banque", "region", "etat")


def lot_annexes(p, idx):
    """Arguments facultatifs du Lot (attributs de temps des arêtes, nœuds annexes) pour les mois idx."""
    av = torch.from_numpy(p.attr_v[idx].astype("float32")) if hasattr(p, "attr_v") else None
    anx = [(torch.from_numpy(getattr(p, "Z_" + t)[idx].astype("float32")),
            torch.from_numpy(getattr(p, "W_" + t)[idx].astype("float32")))
           for t in TYPES_ANNEXES if hasattr(p, "Z_" + t)]
    return {"attr_v": av, "annexes": anx}


def lot_numpy(p, idx, x=None):
    x = p.X if x is None else x
    return Lot(torch.from_numpy(x[idx]).float(), torch.from_numpy(p.dispo[idx]),
               torch.from_numpy(p.secteur[idx] if p.secteur.ndim >= 2 else p.secteur).long(), torch.from_numpy(p.voisins[idx]).long(),
               torch.from_numpy(p.poids_v[idx]).float(), **lot_annexes(p, idx))


def poids_depuis_notes(s, w_idx, masque):
    logits = torch.where(masque, torch.log(w_idx.clamp(min=1e-12)) + s, torch.full_like(s, -1e9))
    return torch.softmax(logits, -1)


def perte_ir(s, lot, ret, w_idx, spread, consecutif, pen_rotation=1.0, poids_mois=None, aversion=None):
    w = poids_depuis_notes(s, w_idx, lot.masque)
    r = torch.nan_to_num(ret)
    e = (w * r).sum(1) - (w_idx * r).sum(1)
    rot = torch.zeros_like(e)
    if len(e) > 1:
        rot[1:] = ((w[1:] - w[:-1]).abs() * spread[1:]).sum(1) * consecutif[1:]
    e = e - pen_rotation * rot
    if aversion is not None:
        # utilité moyenne-variance active (11/12/2026 ; Simon-Weibels-Zimmermann 2026 : l'aversion au risque
        # régularise, un ratio invariant d'échelle ne le fait pas) : −(μ − λ/2·σ²), ×100 pour l'échelle du gradient
        return -100.0 * (e.mean() - 0.5 * float(aversion) * e.var()), e
    if poids_mois is None:
        return -e.mean() / (e.std() + 1e-4), e
    # moyenne et écart-type PONDÉRÉS (mois récents plus lourds, variante « décroissance » du 09/12/2026)
    q = poids_mois / poids_mois.sum()
    m = (q * e).sum()
    sd = ((q * (e - m).pow(2)).sum()).sqrt()
    return -m / (sd + 1e-4), e


def perte_rang(s, cible, masque):
    """−IC moyen (corrélation de Pearson, mois par mois, entre la note et le rang gaussien de la cible) : différentiable,
    un terme par mois et par titre."""
    m = masque & torch.isfinite(cible)
    mf = m.float()
    n = mf.sum(1).clamp(min=2)
    sm = (s * mf).sum(1, keepdim=True) / n.unsqueeze(1)
    sc = (s - sm) * mf
    t = torch.nan_to_num(cible) * mf
    tm = t.sum(1, keepdim=True) / n.unsqueeze(1)
    tc = (t - tm) * mf
    # + 1e-12 SOUS la racine : un mois sans aucune cible donnait sqrt(0) → gradient NaN (testeur, 09/12/2026)
    ic = (sc * tc).sum(1) / ((sc.pow(2).sum(1) * tc.pow(2).sum(1) + 1e-12).sqrt() + 1e-8)
    # mois sans cible (< 10 titres) exclus de la moyenne (relecteur-code : ils la diluaient)
    v = (mf.sum(1) >= 10).float()
    return -(ic * v).sum() / v.sum().clamp(min=1), ic


def penalite_lissage(s, masque, consecutif):
    """Variation relative des notes d'un mois au suivant (mois consécutifs, titres disponibles les deux mois) :
    Σ(s_t − s_{t−1})² / Σ s_t² — sans unité. La perte de rang ignorait les frais : ses notes changeaient trop
    (recherche du 09/12/2026 : Lim-Zohren-Roberts 2019, Jensen-Kelly-Malamud-Pedersen 2025)."""
    if s.shape[0] < 2:
        return s.sum() * 0
    m = (masque[1:] & masque[:-1]).float() * consecutif[1:].unsqueeze(1)
    d = ((s[1:] - s[:-1]) * m).pow(2).sum()
    return d / ((s[1:] * m).pow(2).sum() + 1e-8)


def rendement_horizons(p, idx, horizons):
    """Cible multi-horizon (Blitz et al. 2023) : moyenne de r_cum(h)/√h sur h ∈ horizons, rendement cumulé des h mois
    qui SUIVENT la décision b (p.ret[b] … p.ret[b+h−1]). NaN si un des mois manque."""
    idx = np.asarray(idx, dtype=int)                       # liste vide : np.array([]) serait float (testeur)
    out = np.zeros((len(idx), p.N))
    for h in horizons:
        cum = np.ones((len(idx), p.N))
        for k in range(h):
            j = np.minimum(np.array(idx) + k, p.M - 1)
            r = p.ret[j].astype(np.float64)
            r = np.where(np.array(idx)[:, None] + k < p.M, r, np.nan)
            cum = cum * (1 + r)
        out += (cum - 1) / np.sqrt(h)
    return (out / len(horizons)).astype(np.float32)


def poids_additifs(note, w_idx, dispo, kappa):
    """Portefeuille ADDITIF borné (plan du 09/12/2026, coefficient de transfert) : w = max(w_indice + κ·z/N, 0),
    renormalisé, z = note standardisée parmi les titres disponibles. Le pari est le même en points de poids pour un
    grand et un petit titre (le softmax multiplicatif ne bougeait presque pas les petits poids)."""
    d = dispo & np.isfinite(note)
    wi = np.where(d, w_idx, 0.0)
    if wi.sum() <= 0:
        return wi
    wi = wi / wi.sum()
    if d.sum() < 3:
        return wi
    z = np.zeros_like(wi)
    v = note[d]
    z[d] = (v - v.mean()) / max(v.std(), 1e-9)
    w = np.where(d, np.maximum(wi + kappa * z / d.sum(), 0.0), 0.0)
    return w / w.sum()


def entrainer(p, idx, graine, cfg, variante=None, x=None, modele=None, epoques=None):
    """Entraîne (ou poursuit, démarrage à chaud) un scoreur sur les mois `idx`.

    Réglages (config.yaml → scoreur ; défauts = comportement d'origine) — plan du 09/12/2026 :
    objectif « ir » (Sharpe de l'écart au S&P après frais, d'origine) | « rang » (IC de rang mensuel, cible =
    rendement résiduel au secteur si cible_residuelle) | « mixte » (lambda_rang × rang + (1 − lambda_rang) × ir) ;
    dropout (0) ; arret_anticipe = n derniers mois de la fenêtre (PASSÉS) mis de côté, époque gardée = meilleur IC
    de rang sur ces mois (0 = sans)."""
    S = cfg["scoreur"]
    variante = variante or {}
    if x is None and S.get("couverture_min"):
        x = x_couverture(p, cfg)
    torch.manual_seed(graine)
    np.random.seed(graine)
    if modele is None:
        modele = Scoreur(p.F if x is None else x.shape[-1], int(S["dim"]), gnn=variante.get("gnn", True),
                         attention=variante.get("attention", True), blocs=int(S["blocs"]),
                         lineaire=variante.get("lineaire", False), dropout=float(S.get("dropout", 0.0)),
                         melange_lineaire=float(S.get("melange_lineaire", 0.0)),
                         liens_scalaires=bool(variante.get("liens_scalaires", False)), **dims_graphe(p))
    objectif = str(S.get("objectif", "ir"))
    lam = {"ir": 0.0, "rang": 1.0}.get(objectif, float(S.get("lambda_rang", 0.7)))
    idx = np.array(idx)
    n_ho = int(S.get("arret_anticipe", 0))
    tenu = idx[-n_ho:] if n_ho and len(idx) > n_ho + 12 else idx[:0]
    idx = idx[:len(idx) - len(tenu)]
    # cible multi-horizon (« ir_h136 ») : EMBARGO — un mois b n'est gardé que si ses h mois suivants sont tous dans
    # la fenêtre (donc passés, en période d'entraînement, hors stress) : aucun rendement postérieur à la décision
    horizons = [int(h) for h in (S.get("horizons") or [])]
    if horizons:
        dans = set(idx.tolist())
        idx = np.array([b_ for b_ in idx if all(b_ + k in dans for k in range(max(horizons)))], dtype=idx.dtype)
        if not len(idx):                                   # fenêtre vidée par l'embargo : modèle inchangé
            return modele
    modele.train()
    opt = torch.optim.AdamW(modele.parameters(), lr=float(S["lr"]), weight_decay=float(S["ridge"]) * 100)
    lot = lot_numpy(p, idx, x)
    ret = torch.from_numpy(np.nan_to_num(rendement_horizons(p, idx, horizons) if horizons else p.ret[idx])).float()
    w = torch.from_numpy(p.w_idx[idx]).float()
    sp = torch.from_numpy(p.spread[idx]).float()
    consec = torch.from_numpy(np.r_[0, (np.diff(idx) == 1)].astype(np.float32))
    residuelle = bool(S.get("cible_residuelle", True))
    cible = torch.from_numpy(cible_rangs(p, idx, residuelle)) if lam > 0 else None
    if len(tenu):
        lot_t = lot_numpy(p, tenu, x)
        cible_t = torch.from_numpy(cible_rangs(p, tenu, residuelle))
        meilleur, etat = -np.inf, None
    demi_vie = float(S.get("demi_vie", 0) or 0)            # « décroissance » : mois récents plus lourds (IR)
    poids_mois = (torch.from_numpy(2.0 ** (-(idx[-1] - idx) / demi_vie)).float() if demi_vie > 0 and len(idx)
                  else None)
    pen_lis = float(S.get("pen_lissage", 0) or 0)          # « mixte_rot » : notes stables d'un mois au suivant
    n_ep = int(epoques or S["epoques"])
    for ep in range(n_ep):
        opt.zero_grad()
        s = modele(lot)
        perte = 0.0
        if lam < 1:
            perte = (1 - lam) * perte_ir(s, lot, ret, w, sp, consec, float(S["turnover_pen"]), poids_mois,
                                         aversion=float(S["aversion"]) if objectif == "mv" else None)[0]
        if lam > 0:
            perte = perte + lam * perte_rang(s, cible, lot.masque)[0]
        if pen_lis > 0:
            perte = perte + pen_lis * penalite_lissage(s, lot.masque, consec)
        perte.backward()
        nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        opt.step()
        if len(tenu) and (ep % 5 == 4 or ep == n_ep - 1):
            modele.eval()
            with torch.no_grad():
                ic_t = -float(perte_rang(modele(lot_t), cible_t, lot_t.masque)[0])
            modele.train()
            if ic_t > meilleur:
                meilleur, etat = ic_t, {k: v.detach().clone() for k, v in modele.state_dict().items()}
    if len(tenu) and etat is not None:
        modele.load_state_dict(etat)
    return modele


def x_couverture(p, cfg):
    """Entrées filtrées par COUVERTURE (11/12/2026 ; AIPM §4.1 : < 30 % de manquants ; 02 #8 : jusqu'à 90 % de vide
    gardé, NaN → rang médian 0 indiscernable d'une vraie médiane). Couverture = part des valeurs ≠ 0 parmi les titres
    disponibles, mesurée sur les mois de décision dont le rendement est ≤ scoreur.couverture_ref (PASSÉ du premier
    mois noté ; mêmes colonnes pour toutes les décisions → démarrage à chaud possible). Colonnes gardées si couverture
    ≥ couverture_min ; pour celles qui ont ≥ 5 % de manquants, un indicateur de manque (x == 0) est ajouté.
    Mis en cache sur le panneau (p.x_scoreur), utilisé aussi par predire."""
    if getattr(p, "x_scoreur", None) is not None:
        return p.x_scoreur
    S = cfg["scoreur"]
    ref = _mois(str(S.get("couverture_ref", "2013-05")))
    mois_ref = [a for a in range(p.M) if p.mois[a] + 1 <= ref and periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"]
    v = p.X[mois_ref][p.dispo[mois_ref]]
    couv = (v != 0).mean(0)
    garde = np.where(couv >= float(S["couverture_min"]))[0]
    drap = garde[couv[garde] < 0.95]
    x = np.concatenate([p.X[:, :, garde], (p.X[:, :, drap] == 0).astype(np.float32) - 0.5], -1)
    p.x_scoreur = np.ascontiguousarray(x, dtype=np.float32)
    p.x_scoreur_colonnes = [p.meta["colonnes"][k] for k in garde] + ["manque_" + p.meta["colonnes"][k] for k in drap]
    return p.x_scoreur


@torch.no_grad()
def predire(modele, p, idx, x=None):
    if x is None:
        x = getattr(p, "x_scoreur", None)
    modele.eval()
    return modele(lot_numpy(p, np.array(idx), x)).numpy()


# ---------------------------------------------------------------------------------------------------------------
# Walk-forward parallèle

_P = {}


def _init(path, cfg, variante, sans=None):
    import os
    torch.set_num_threads(int(os.environ.get("SCOREUR_FILS", 2)))
    from ig.donnees.panneau import Panneau
    _P["p"] = Panneau(path, sans=list(sans) if sans is not None else _sources_exclues(), leger=True)
    if os.environ.get("SCOREUR_COMPACT"):              # mémoire (comme l'ablation) : change très légèrement les notes
        _P["p"].voisins = _P["p"].voisins.astype(np.int16)
        _P["p"].poids_v = _P["p"].poids_v.astype(np.float16)
    _P["cfg"] = cfg
    _P["variante"] = variante


def _tache(args):
    """Une graine : tout le walk-forward, chaque mois repartant du modèle du mois précédent (démarrage à chaud)."""
    plan, graine = args
    p, cfg = _P["p"], _P["cfg"]
    S = cfg["scoreur"]
    modele, sorties = None, []
    for k, (a, cibles) in enumerate(plan):
        idx = mois_entrainement(p, a, cfg)
        modele = entrainer(p, idx, graine * 1000 + k, cfg, _P["variante"], x=_P.get("x"), modele=modele,
                           epoques=None if k == 0 else S.get("epoques_suite", 30))
        sorties.append((cibles, predire(modele, p, cibles, x=_P.get("x"))))
    return graine, sorties


def plan_walk_forward(p, cfg):
    """[(a_reentrainement, [mois prédits])] : un modèle par mois jusqu'au gel, puis le modèle gelé."""
    S = cfg["scoreur"]
    gel = _mois(S["geler_apres"])
    # dernier mois de décision dont le rendement est lisible (verrou du test)
    lisibles = [a for a in range(p.M) if np.isfinite(p.bench[a])]
    dernier = lisibles[-1]
    plan = []
    for a in range(p.M):
        if a > dernier:
            break
        n = len(mois_entrainement(p, a, cfg))
        if n < int(S["fenetre_min_mois"]):
            continue
        if p.mois[a] <= gel:
            plan.append((a, [a]))
        else:
            break
    if plan:
        a_gel = plan[-1][0]
        plan[-1] = (a_gel, list(range(a_gel, dernier + 1)))
    return plan


def walk_forward(cfg, variante=None, nom="scores", path=None, verbose=True, sans=()):
    """`sans` : sources retirées EN PLUS de config.yaml (variante choisie par l'ablation, ex. sans voisins)."""
    from ig.donnees.panneau import Panneau
    path = path or chemin("donnees", "derive", "panneau.npz")
    sans = sorted(set(_sources_exclues()) | set(sans))
    p = Panneau(path, sans=sans, leger=True)
    S = cfg["scoreur"]
    G = int(S["graines"])
    plan = plan_walk_forward(p, cfg)
    brut = np.full((G, p.M, p.N), np.nan, np.float32)
    if verbose:
        print("scoreur : %d réentraînements × %d graines, de %s à %s" % (len(plan), G, p.mois[plan[0][0]],
                                                                         p.mois[plan[-1][0]]), flush=True)
    with ProcessPoolExecutor(int(S["processus"]), initializer=_init, initargs=(path, cfg, variante, sans)) as ex:
        for g, sorties in ex.map(_tache, [(plan, g) for g in range(G)]):
            for cibles, s in sorties:
                brut[g, cibles] = s
            if verbose:
                print("  graine %d terminée" % g, flush=True)
    note, sigma = agreger(brut, p.dispo)
    # sources retirées ENREGISTRÉES (relecteur-code, 10/12/2026 : le PPO doit charger le même panneau que le scoreur)
    np.savez_compressed(chemin("donnees", "derive", nom + ".npz"), brut=brut, note=note, sigma=sigma,
                        sans=np.array(sorted(sans), dtype="U64"))
    return brut, note, sigma


def agreger(brut, dispo):
    """z-score en coupe par graine, puis moyenne (note) et écart-type (σ) entre graines."""
    G, M, N = brut.shape
    z = np.full_like(brut, np.nan)
    for g in range(G):
        for a in range(M):
            ok = dispo[a] & np.isfinite(brut[g, a])
            if ok.sum() > 2:
                v = brut[g, a, ok]
                z[g, a, ok] = (v - v.mean()) / max(v.std(), 1e-9)
    with np.errstate(all="ignore"):
        note = np.nanmean(z, 0)
        sigma = np.nanstd(z, 0)
    return note.astype(np.float32), sigma.astype(np.float32)
