"""Ablation des sources en WALK-FORWARD HORS ÉCHANTILLON sur l'ENTRAÎNEMENT (≤ entrainement_fin, hors stress) : que
perd le scoreur sans chaque source ? (audit de l'architecte du 09/12/2026, B3 ; décision de l'utilisateur : la
validation 2021-2022 est réservée au modèle final — l'ancienne version mesurait sur ces 24 mois.)

Pour chaque variante (complet, sans une source, sans tous les ajouts, variantes de modèle) et chaque graine : le
scoreur est réentraîné tous les PAS mois (démarrage à chaud) sur la fenêtre passée (scoreur.mois_entrainement, 36 à
60 mois) et note les PAS mois SUIVANTS, jamais vus. Portefeuille « S&P amélioré » w = softmax(log w_indice + note),
mesuré contre l'indice, net du spread × rotation. Mesures (moyenne et écart-type entre graines) : rendement
excédentaire annualisé, ratio d'information, IC de rang. Aucun mois de validation ni de test n'est lu.
Critère (écrit avant les résultats) : une source n'est retirée que si, SANS elle, l'IR ET l'IC sont meilleurs pour
TOUTES les graines (ΔIR > 0 et ΔIC > 0 sur 3 graines sur 3) ; sinon elle est gardée.
Sortie : resultats/verification/ablation_sources.csv (+ _graines.csv)

Usage : python scripts/ablation_sources.py [graines=3] [variantes séparées par des virgules ; défaut : PRIORITAIRES]
        ABLATION_PAS=6 (mois entre deux réentraînements), ABLATION_PROCESSUS=2
        listes nommées : CLOUD_FINAL (cloud, 10 graines, ABLATION_PAS=1), SOURCES_L50 (sources sur le meilleur modèle)
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402

AJOUTS = ["vtnic", "inities", "y9c", "ritter", "fluidite", "gpr", "cli", "metro", "evenements", "fnspid", "facteurs_plus", "jkp", "cape", "regions", "aqr", "texte_10k", "qcew", "valeur_relative_tnic", "ppi",
          "vol_cboe", "positions_cftc", "ftd", "splc_poids"]   # DEC-82 à DEC-85
# chaque source retirable est testée SEULE (audit de l'architecte du 09/12/2026, I4 : osap, tnic, etat, effectifs,
# lazy_prices, kpss, regles, somme_parties, arêtes actionnaires et liens nommés n'étaient pas testés) ;
# « sans_tous_ajouts » garde son sens : le modèle sans les ajouts postérieurs au modèle de base
from ig.donnees.panneau import Panneau as _P  # noqa: E402
TOUTES = sorted(_P.SOURCES_RETIRABLES)
VARIANTES = {"complet": [], **{"sans_" + s: [s] for s in TOUTES}, "sans_tous_ajouts": AJOUTS}
# variantes de MODÉLISATION (même panneau) : réglages du scoreur remplacés
REGLAGES = {"complet_blocs2": {"blocs": 2},            # messages à deux pas : fournisseur de mon fournisseur…
            # pistes de l'architecte du 09/12/2026 (sur-apprentissage : ~2 000-3 600 paramètres par mois d'entraînement)
            "complet_d32": {"dim": 32, "ridge": 1e-3, "epoques_suite": 15},
            "sans_gnn_d32": {"dim": 32, "ridge": 1e-3, "epoques_suite": 15},
            "sans_gnn_f120": {"fenetre_mois": 120}}    # plus de mois par modèle (question de l'utilisateur : plus d'années ?)
MODELES = {"sans_gnn": {"gnn": False},                 # même entrées, sans messages entre nœuds (comparateur du graphe)
           "sans_gnn_d32": {"gnn": False}, "sans_gnn_f120": {"gnn": False}}
# plan du 09/12/2026 (architecte + littérature) : variantes « m_ » = modélisation, même panneau. Base = d32 régularisé.
#   perte : rang (IC de rang mensuel du rendement résiduel au secteur) ou mixte (0,7 rang + 0,3 IR) ;
#   régularisation : dropout 0,2 + arrêt anticipé sur les 6 derniers mois (passés) de la fenêtre ;
#   portefeuille : additif borné κ (kappa) au lieu du softmax multiplicatif (mesure seulement) ;
#   plancher : modèle LINÉAIRE (ridge) avec la perte de rang ; fenêtre 120 mois.
_D32 = {"dim": 32, "ridge": 1e-3, "epoques_suite": 15}
_RANG = dict(_D32, objectif="rang")
_REG = {"dropout": 0.2, "arret_anticipe": 6}
PISTES = {
    "m_rang":          (_RANG, {"gnn": False}),
    "m_mixte":         (dict(_D32, objectif="mixte", lambda_rang=0.7), {"gnn": False}),
    "m_rang_reg":      (dict(_RANG, **_REG), {"gnn": False}),
    "m_rang_f120":     (dict(_RANG, fenetre_mois=120), {"gnn": False}),
    "m_rang_reg_f120": (dict(_RANG, fenetre_mois=120, **_REG), {"gnn": False}),
    "m_lineaire_rang": (dict(_RANG), {"lineaire": True}),
    # portefeuille additif : PAS de réentraînement (même modèle) → ABLATION_KAPPAS dans scripts/ablation_ensemble.py
    # recherche internet du 09/12/2026 (8 variantes ; 1-3 sans réentraînement : scripts/ablation_portefeuille.py)
    "m_mixte_rot":     (dict(_D32, objectif="mixte", lambda_rang=0.7, pen_lissage=1.0), {"gnn": False}),   # 4
    "m_ir_h136":       (dict(_D32, horizons=[1, 3, 6]), {"gnn": False}),                                   # 5
    "m_d32_decroiss":  (dict(_D32, fenetre_mois=120, demi_vie=36), {"gnn": False}),                        # 6
    "m_d32_lin50":     (dict(_D32, melange_lineaire=0.5), {"gnn": False}),                                 # 8
    # sources ajoutées au panneau (reconstruction) : la variante « sans » se compare à sans_gnn_d32 (même panneau)
    "m_d32_sans_voisins": (_D32, {"gnn": False}),
    "m_d32_sans_retour_saison": (_D32, {"gnn": False}),                                                    # 7
    # combinaisons des gagnantes du 09/12/2026 (non encore testées ensemble)
    "m_d32_lin50_sans_voisins": (dict(_D32, melange_lineaire=0.5), {"gnn": False}),
    "m_d32_lin50_decroiss": (dict(_D32, melange_lineaire=0.5, fenetre_mois=120, demi_vie=36), {"gnn": False}),
    # 11/12/2026, panneau corrigé (flottant) et embargo d'un mois : référence refaite (« _p2 ») + options d'entraînement
    "m_l50sv_p2":      (dict(_D32, melange_lineaire=0.5), {"gnn": False}),
    "m_l50sv_mv_p2":   (dict(_D32, melange_lineaire=0.5, objectif="mv", aversion=100.0), {"gnn": False}),
    "m_l50sv_couv_p2": (dict(_D32, melange_lineaire=0.5, couverture_min=0.7), {"gnn": False}),
    # graphe à K scalaires (AIPM) : AVEC les rendements des voisins retirés des entrées (ils seraient redondants)
    "m_l50_liens_p2":  (dict(_D32, melange_lineaire=0.5), {"gnn": False, "liens_scalaires": True}),
    # GNN avec les réglages gagnants (la référence GNN de l'entraînement final, demande de l'utilisateur)
    "m_gnn_d32_lin50": (dict(_D32, melange_lineaire=0.5), {}),
    # avec GNN (lents : à faire sur le cloud), mêmes changements
    "m_gnn_rang":      (_RANG, {}),
    "m_gnn_rang_reg":  (dict(_RANG, **_REG), {}),
    "m_gnn_rang_reg_f120": (dict(_RANG, fenetre_mois=120, **_REG), {}),
}
for _n, (_r, _m) in PISTES.items():
    REGLAGES[_n], MODELES[_n] = _r, _m
PISTES_MAC = [n for n in PISTES if not n.startswith("m_gnn")]
VARIANTES.update({k: [] for k in list(REGLAGES) + list(MODELES)})
# variantes « sans source » AVEC les réglages d32 (comparées à sans_gnn_d32, même panneau reconstruit)
VARIANTES["m_d32_sans_voisins"] = ["voisins_rendements"]
VARIANTES["m_d32_sans_retour_saison"] = ["retour_saison"]
VARIANTES["m_d32_lin50_sans_voisins"] = ["voisins_rendements"]
for _n in ("m_l50sv_p2", "m_l50sv_mv_p2", "m_l50sv_couv_p2", "m_l50_liens_p2"):
    VARIANTES[_n] = ["voisins_rendements"]

# ---- ablation des SOURCES sur le MEILLEUR modèle (d32 + 0,5 linéaire, sans GNN) : ~80 s par graine, faisable sur le
# Mac ; remplace l'ablation des sources sur l'ancien modèle GNN dim 64 (qu'on n'utilisera pas)
_L50 = dict(_D32, melange_lineaire=0.5)
for _s in TOUTES:
    REGLAGES["l50_sans_" + _s], MODELES["l50_sans_" + _s], VARIANTES["l50_sans_" + _s] = _L50, {"gnn": False}, [_s]
SOURCES_L50 = ["m_d32_lin50"] + ["l50_sans_" + _s for _s in TOUTES]

# ---- LISTE DU CLOUD (décision de l'utilisateur du 09/12/2026 : garder les plus pertinentes ; les 5 meilleures + le
# GNN pour l'entraînement final). Critère de sélection : IR des 3 graines combinées sur 2010-2020 (le 09/12) ; les
# variantes ÉCHOUÉES (pertes de rang, horizons multiples, lissage, portefeuille additif, neutralité sectorielle, GNN
# profond, GNN avec perte de rang) sont retirées. À lancer avec 10 graines et réentraînement CHAQUE mois
# (ABLATION_PAS=1) — mêmes mois 2010-2020, aucun mois de validation ni de test.
CLOUD_FINAL = [
    "m_d32_lin50",               # IR 0,99 (nouveau panneau) — meilleure
    "m_d32_lin50_sans_voisins",  # combinaison des deux meilleurs ingrédients
    "m_d32_sans_voisins",        # IR 0,94
    "sans_gnn_d32",              # IR 0,87 — référence
    "m_d32_lin50_decroiss",      # combinaison avec la décroissance (0,80 seule)
    "m_gnn_d32_lin50",           # le GNN avec les réglages gagnants (comparateur du graphe)
]
PRIORITAIRES = ["complet", "sans_tous_ajouts", "sans_gnn", "complet_blocs2"]


def transformer_notes(p, mois, notes, lissage=0.0, neutre=False):
    """Variantes de PORTEFEUILLE sans réentraînement (recherche du 09/12/2026) :
    - lissage κ : s̃_t = κ·s̃_{t−1} + (1 − κ)·s_t sur mois consécutifs (Gârleanu-Pedersen 2013 : aller partiellement
      vers la cible, moins de rotation) ; un titre nouveau part de sa note du mois ;
    - neutre : note moins sa moyenne pondérée par l'indice dans son secteur (FF49) → paris intra-secteur seulement."""
    out = np.array(notes, dtype=np.float64, copy=True)
    if neutre:
        for k, a in enumerate(mois):
            sec = p.secteur[a][..., 0] if p.secteur.ndim == 3 else p.secteur[a]
            d = p.dispo[a] & np.isfinite(out[k])
            for g in np.unique(sec[d]):
                m_ = d & (sec == g)
                w_ = p.w_idx[a][m_]
                out[k, m_] -= (w_ * out[k, m_]).sum() / max(w_.sum(), 1e-12)
    if lissage:
        for k in range(1, len(mois)):
            if mois[k] == mois[k - 1] + 1:
                prec = out[k - 1]
                ok = np.isfinite(prec) & np.isfinite(out[k])
                out[k, ok] = lissage * prec[ok] + (1 - lissage) * out[k, ok]
    return out.astype(np.float32)


def mesurer(p, mois, notes, kappa=None):
    """Rendement excédentaire net (spread × rotation entre mois consécutifs) et IC de rang, mois par mois, du
    portefeuille w = softmax(log w_indice + note) — ou, si kappa, du portefeuille ADDITIF borné
    (scoreur.poids_additifs)."""
    from ig.scoreur import poids_additifs
    e, ic = [], []
    w_prec, a_prec = None, None
    for k, a in enumerate(mois):
        d = p.dispo[a] & np.isfinite(p.ret[a])
        if kappa:
            w = poids_additifs(notes[k], p.w_idx[a], d, float(kappa))
        else:
            lg = np.where(d, np.log(np.maximum(p.w_idx[a], 1e-12)) + notes[k], -np.inf)
            w = np.exp(lg - lg.max())
            w /= w.sum()
        wi = np.where(d, p.w_idx[a], 0.0)
        wi /= wi.sum()
        r = np.nan_to_num(p.ret[a])
        consec = a_prec is not None and a == a_prec + 1
        frais = float((np.abs(w - w_prec) * p.spread[a]).sum()) if consec else 0.0
        e.append(float(w @ r - wi @ r - frais))
        ic.append(pd.Series(notes[k][d]).corr(pd.Series(p.ret[a][d]), method="spearman"))
        w_prec, a_prec = w, a
    return np.array(e), ic


def _tache(args):
    nom, retirees, graine = args
    import torch
    torch.set_num_threads(int(os.environ.get("ABLATION_FILS", 3)))   # 3 sur le Mac ; ajustable sur le cloud
    from ig import scoreur
    from ig.donnees.panneau import Panneau
    from ig.periodes import periode_du_mois
    cfg = charger_config()
    cfg["scoreur"].update(REGLAGES.get(nom, {}))
    exclues = list(cfg.get("entrainement_variantes", {}).get("sources_exclues") or [])
    # mémoire (8 Go) : tableaux d'affichage jamais chargés (Panneau.LEGERS_INUTILES), indices et poids compactés
    p = Panneau(sans=sorted(set(exclues) | set(retirees)), leger=True)
    p.voisins = p.voisins.astype(np.int16)
    p.poids_v = p.poids_v.astype(np.float16)
    t0 = time.time()
    pas = int(os.environ.get("ABLATION_PAS", 6))
    S = cfg["scoreur"]
    # mois notés : ceux de l'ENTRAÎNEMENT (rendement du mois suivant en période « entrainement », donc hors stress et
    # ≤ entrainement_fin) qui ont au moins fenetre_min_mois de passé ; dates de réentraînement tous les `pas` mois
    cand = [a for a in range(p.M - 1) if periode_du_mois(p.mois[a] + 1, cfg) == "entrainement" and np.isfinite(p.bench[a])
            and len(scoreur.mois_entrainement(p, a, cfg)) >= int(S["fenetre_min_mois"])]
    notes, modele = [], None
    for k0 in range(0, len(cand), pas):
        bloc = cand[k0:k0 + pas]
        idx = scoreur.mois_entrainement(p, bloc[0], cfg)        # passé strict du premier mois du bloc
        modele = scoreur.entrainer(p, idx, 10_000 + graine, cfg, variante=MODELES.get(nom), modele=modele,
                                   epoques=None if modele is None else int(S["epoques_suite"]))
        notes.append(scoreur.predire(modele, p, bloc))
    notes = np.concatenate(notes).astype(np.float32)
    # notes SCELLÉES de la validation (10/12/2026 : éviter de refaire tout le walk-forward pour l'entraînement final) :
    # le dernier modèle, entraîné sur des mois ≤ entrainement_fin, note les mois de VALIDATION sans rien en apprendre ;
    # rangées à part, jamais lues par l'ablation (scripts/assembler_scores.py les réunit pour le PPO). Aucun mois de test.
    if os.environ.get("ABLATION_SCELLER", "1") != "0" and modele is not None:
        val = [a for a in range(p.M) if periode_du_mois(p.mois[a] + 1, cfg) == "validation"]
        if val:
            d_s = chemin("resultats", "verification", "ablation_notes_scellees")
            os.makedirs(d_s, exist_ok=True)
            np.savez_compressed(os.path.join(d_s, "%s_g%d.npz" % (nom, graine)), mois=np.array(val),
                                notes=scoreur.predire(modele, p, val).astype(np.float32),
                                sans=np.array(sorted(set(exclues) | set(retirees)), dtype="U64"))
    # notes enregistrées : combinaison des graines et contrôle négatif calculés ensuite sans réentraîner
    # (scripts/ablation_ensemble.py)
    d_ = chemin("resultats", "verification", "ablation_notes")
    os.makedirs(d_, exist_ok=True)
    np.savez_compressed(os.path.join(d_, "%s_g%d.npz" % (nom, graine)), mois=np.array(cand), notes=notes)
    # perte de rang : seule l'ORDRE des notes est appris, pas leur amplitude (test de fumée du 09/12 : IC 0,017 mais
    # excédent ≈ 0, notes minuscules) → notes standardisées en coupe, comme le pipeline final (scoreur.agreger)
    mes = notes
    if str(S.get("objectif", "ir")) != "ir":
        from ig.scoreur import agreger
        b_ = np.full((1, p.M, p.N), np.nan, np.float32)
        b_[0, cand] = notes
        mes = agreger(b_, p.dispo)[0][cand]
    if S.get("lissage_notes") or S.get("neutre_secteur"):
        mes = transformer_notes(p, cand, mes, float(S.get("lissage_notes") or 0), bool(S.get("neutre_secteur")))
    e, ic = mesurer(p, cand, mes, S.get("portefeuille_kappa"))
    val = cand
    e = np.array(e)
    return {"variante": nom, "graine": graine, "excedent_an": e.mean() * 12, "ir": e.mean() / (e.std() + 1e-12) *
            np.sqrt(12), "ic": float(np.nanmean(ic)), "mois": len(val), "secondes": time.time() - t0}


def main():
    graines = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    listes = {"CLOUD_FINAL": CLOUD_FINAL, "SOURCES_L50": SOURCES_L50, "PRIORITAIRES": PRIORITAIRES}
    noms = (listes.get(sys.argv[2]) or sys.argv[2].split(",")) if len(sys.argv) > 2 else PRIORITAIRES
    # reprise après une coupure (cloud, 10/12/2026 : processus tué faute de mémoire) : graines déjà faites sautées
    debut = int(os.environ.get("ABLATION_GRAINE_DEBUT", 0))
    taches = [(n, VARIANTES[n], g) for n in noms for g in range(debut, graines)]
    proc = int(os.environ.get("ABLATION_PROCESSUS", 2))   # 2 : au-delà, la machine (8 Go) échange avec le disque
    lignes = []
    with ProcessPoolExecutor(proc) as ex:
        for r in ex.map(_tache, taches):
            lignes.append(r)
            print("%-18s graine %d : excédent %+.2f %%/an, IR %+.2f, IC %+.4f (%.0f s)" % (
                r["variante"], r["graine"], 100 * r["excedent_an"], r["ir"], r["ic"], r["secondes"]), flush=True)
    d = pd.DataFrame(lignes)
    # FUSION avec les résultats existants (11/12/2026 : l'écrasement avait effacé le tableau des 30 graines du cloud) :
    # les lignes (variante, graine) relancées remplacent les anciennes, les autres sont gardées
    f_g = chemin("resultats", "verification", "ablation_sources_graines.csv")
    if os.path.exists(f_g):
        anc = pd.read_csv(f_g)
        cle = set(zip(d["variante"], d["graine"]))
        anc = anc[[(v_, g_) not in cle for v_, g_ in zip(anc["variante"], anc["graine"])]]
        d_tout = pd.concat([anc, d], ignore_index=True)
    else:
        d_tout = d
    d_tout.to_csv(f_g, index=False)
    t = d.groupby("variante").agg(excedent_an=("excedent_an", "mean"), excedent_sd=("excedent_an", "std"),
                                  ir=("ir", "mean"), ir_sd=("ir", "std"), ic=("ic", "mean"), graines=("graine", "size"))
    ref = t.loc["complet"] if "complet" in t.index else None
    if ref is not None:
        t["delta_ir_vs_complet"] = t["ir"] - ref["ir"]
        t["delta_ic_vs_complet"] = t["ic"] - ref["ic"]
        # critère écrit AVANT les résultats : retirer seulement si, sans la source, IR ET IC meilleurs pour TOUTES les
        # graines (comparaison graine par graine avec « complet »)
        c = d[d["variante"] == "complet"].set_index("graine")
        mieux = {}
        for v_, g_ in d.groupby("variante"):
            g_ = g_.set_index("graine")
            j_ = g_.index.intersection(c.index)
            mieux[v_] = int(((g_.loc[j_, "ir"] > c.loc[j_, "ir"]) & (g_.loc[j_, "ic"] > c.loc[j_, "ic"])).sum())
        t["graines_mieux_sans"] = pd.Series(mieux)
        t["verdict"] = np.where((t["graines_mieux_sans"] == t["graines"]) & (t.index != "complet")
                                & t.index.str.startswith("sans_"), "retirer", "garder")
    t = t.reindex([n for n in noms if n in t.index])
    f_t = chemin("resultats", "verification", "ablation_sources.csv")
    if os.path.exists(f_t):                                   # fusion : variantes non relancées gardées
        anc = pd.read_csv(f_t, index_col=0)
        t_tout = pd.concat([anc[~anc.index.isin(t.index)], t])
    else:
        t_tout = t
    t_tout.to_csv(f_t)
    print("\n" + t.round(4).to_string())


if __name__ == "__main__":
    main()
