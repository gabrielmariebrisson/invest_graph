"""Rapport 03 : poids donnés par rapport au S&P 500 et décisions du PPO (2013-2020, mois d'ENTRAÎNEMENT seulement).

Panneau d'AVANT la correction du flottant (celui des modèles). Aucun entraînement : les politiques B chef_lineaire
finales (entraînées sur tous les mois d'entraînement) sont seulement RELUES ; libre_long : CSV mensuel hors
échantillon (2 blocs). Aucun mois de rendement > 2020-12 n'est lu (assert).
Usage : .venv/bin/python <ce script>   (depuis la racine du projet)
"""
import gc
import json
import os
import sys
import types

import numpy as np
import pandas as pd
import torch

R = "/Users/gabrielmariebrisson/Documents/invest_graphe"
sys.path.insert(0, R)
sys.path.insert(0, R + "/scripts")
from ig import charger_config  # noqa: E402
from ig import ppo_v2 as V2  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402
from exporter_explorateur import noms_ff49  # noqa: E402

OUT = R + "/resultats/verification/rapport_20261211"
os.makedirs(OUT, exist_ok=True)
cfg = charger_config()
S = R + "/donnees/derive/sauvegarde_20261211_avant_flottant/"
meta = json.load(open(S + "panneau_meta.json"))
z = np.load(S + "panneau.npz")
p = types.SimpleNamespace()
for k in ["dispo", "w_idx", "cap", "ret", "bench", "cash", "ctx", "spread"]:
    setattr(p, k, z[k])
p.secteur = z["secteur"][..., 0]
cols = meta["colonnes"]
CAR = ["beta_12m", "vol_12m", "mom_12_1", "taille"]
X = z["X"]
F = {c: X[:, :, cols.index(c)].astype(np.float64).copy() for c in CAR}
del X
gc.collect()
p.mois = pd.PeriodIndex(meta["mois"], freq="M")
p.M, p.N = len(p.mois), len(meta["tickers"])
p.meta = {"ctx": meta["ctx"]}
TK = np.array(meta["tickers"])
FF = noms_ff49()

SC = {"GNN": "scores_m_gnn_d32_lin50", "L": "scores_m_d32_lin50_sans_voisins", "S": "scores_m_d32_sans_voisins"}
NOTE, SIG = {}, {}
for k, f in SC.items():
    s = np.load(R + "/donnees/derive/%s.npz" % f)
    NOTE[k], SIG[k] = s["note"], s["sigma"]


def ent_de(note):
    return [a for a in range(p.M) if periode_du_mois(p.mois[a] + 1, cfg) == "entrainement"
            and np.isfinite(note[a][p.dispo[a]]).any()]


ENT = {k: ent_de(NOTE[k]) for k in SC}
MO = ENT["GNN"]
assert all(ENT[k] == MO for k in SC), "mois différents selon le scoreur"
assert max(p.mois[a] + 1 for a in MO) <= pd.Period("2020-12", "M") and min(p.mois[a] for a in MO).year >= 2013
print("mois de décision :", len(MO), p.mois[MO[0]], "→", p.mois[MO[-1]])
AN = {an: [a for a in MO if p.mois[a].year == an] for an in range(2013, 2021)}


def poids(note, a, m, c=0.0):
    w, _ = V2.poids(note[[a]], p.w_idx[[a]], p.dispo[[a]], np.array([float(m)]), np.array([float(c)]))
    return w[0]


def w_indice(a):
    wi = np.where(p.dispo[a], p.w_idx[a], 0.0).astype(np.float64)
    return wi / wi.sum()


# ------------------------------------------------------------------ m mensuels : règle fixe (protocole par bloc)
M = {}            # méthode -> {a: (m, c)} ou poids moyens
R_ = {}           # méthode -> {a: r}
verif = []
for k in SC:
    M["regle_" + k], R_["regle_" + k], R_["scoreur_" + k] = {}, {}, {}
    for an, bloc in AN.items():
        ex = set(range(min(bloc) - 3, max(bloc) + 4))
        nb = V2.Norme(p, [a for a in MO if a not in ex])
        for regle in ("volatilite", "scoreur"):
            s_ = V2.derouler(p, cfg, NOTE[k], SIG[k], bloc, regle, nb)
            for x in s_:
                if regle == "volatilite":
                    M["regle_" + k][x["a"]] = (x["m"], 0.0)
                    R_["regle_" + k][x["a"]] = x["r"]
                else:
                    R_["scoreur_" + k][x["a"]] = x["r"]
            r = np.array([x["r"] for x in s_])
            verif.append({"scoreur": k, "bloc": an, "methode": regle, "excedent_an_recalc": float(np.expm1(r.mean() * 12))})
    M[k] = {a: (1.0, 0.0) for a in MO}
v = pd.DataFrame(verif)
blocs_csv = {k: pd.read_csv(R + "/resultats/verification/final_%s/ppo_v2_chef_lineaire_blocs.csv" % f) for k, f in SC.items()}
ctl = []
for r in v.itertuples():
    b = blocs_csv[r.scoreur]
    ref = b[(b.bloc == r.bloc) & (b.methode == r.methode)]["excedent_an"].iloc[0]
    ctl.append(abs(ref - r.excedent_an_recalc))
print("CONTRÔLE reproduction règle/scoreur vs blocs CSV : écart max %.2e (n=%d)" % (max(ctl), len(ctl)))

# ------------------------------------------------------------------ B chef_lineaire GNN : politiques finales relues
VB = {"type": "chef"}
nf = V2.Norme(p, MO)                    # = la normalisation de l'entraînement final (tous les mois d'entraînement)
pols = []
for g in range(10):
    pol = V2.PolitiqueChef(5)
    pol.load_state_dict(torch.load(R + "/resultats/verification/final_scores_m_gnn_d32_lin50/ppo_v2_chef_lineaire_g%d.pt" % g))
    pol.eval()
    pols.append(pol)
dec = []
for an, bloc in AN.items():
    s_r = V2.derouler(p, cfg, NOTE["GNN"], SIG["GNN"], bloc, "volatilite", nf)
    s_e = V2.derouler(p, cfg, NOTE["GNN"], SIG["GNN"], bloc, "ensemble", nf, pols, V=VB)
    nf.preparer_cusum(bloc)
    for i, a in enumerate(bloc):
        o = nf.obs(p, [a], SIG["GNN"], chef=True)
        mr = nf.m_regle(p, [a])
        ms = np.array([float(q.m_esperance(o, mr)[0]) for q in pols])
        pis = np.array([torch.softmax(q(torch.from_numpy(o))[0], -1).detach().numpy()[0] for q in pols])
        dec.append({"a": a, "mois_decision": str(p.mois[a]), "mois_tenu": str(p.mois[a] + 1),
                    "z_vol_sp_1m": o[0, 0], "z_vix": o[0, 1], "z_dispersion_1m": o[0, 2], "cusum_S_sur_h": o[0, 3],
                    "alerte_cusum": o[0, 4], "m_regle": float(mr[0]), "m_B_graines_med": float(np.median(ms)),
                    "m_B_graines_min": ms.min(), "m_B_graines_max": ms.max(), "m_B_ensemble": s_e[i]["m"],
                    "pi_prudent_0.6": pis[:, 0].mean(), "pi_regle_1.0": pis[:, 1].mean(), "pi_agressif_1.3": pis[:, 2].mean(),
                    "r_B": s_e[i]["r"], "r_regle_meme_norme": s_r[i]["r"]})
D = pd.DataFrame(dec)
D["mult_B"] = D["m_B_ensemble"] / D["m_regle"]
M["B_GNN"] = {r.a: (r.m_B_ensemble, 0.0) for r in D.itertuples()}
R_["B_GNN"] = dict(zip(D.a, D.r_B))

# observations complémentaires (causales)
cum = np.cumsum(np.log1p(np.nan_to_num(p.bench.astype(np.float64))))
B30 = np.load(R + "/donnees/derive/scores_m_gnn_d32_lin50.npz")["brut"]
extra = []
for a in D.a:
    d = p.dispo[a] & np.isfinite(NOTE["GNN"][a])
    dd = cum[a - 1] - cum[:a].max()          # perte depuis le sommet du S&P, rendements connus à la décision
    br = B30[:, a, :][:, d].astype(np.float64)
    acc = np.nanmean([np.corrcoef(br[g], NOTE["GNN"][a][d])[0, 1] for g in range(br.shape[0])])
    extra.append({"drawdown_sp": dd, "dispersion_notes": float(np.std(NOTE["GNN"][a][d])), "accord_graines": acc,
                  "vol_sp_1m_brut": float(p.ctx[a, meta["ctx"].index("vol_sp_1m")]),
                  "vix_brut": float(p.ctx[a, meta["ctx"].index("vix")]),
                  "sp_12m": float(p.ctx[a, meta["ctx"].index("sp_12m")]),
                  "ecart_credit": float(p.ctx[a, meta["ctx"].index("ecart_credit")])})
del B30
gc.collect()
D = pd.concat([D, pd.DataFrame(extra)], axis=1)
D["delta_B_moins_regle"] = D.r_B - D.r_regle_meme_norme
D.to_csv(OUT + "/03g_ppo_B_decisions_mensuelles.csv", index=False)

OBS = ["z_vol_sp_1m", "z_vix", "z_dispersion_1m", "cusum_S_sur_h", "alerte_cusum", "drawdown_sp", "dispersion_notes",
       "accord_graines", "sp_12m", "ecart_credit"]
cor = []
for y in ["mult_B", "m_B_ensemble", "m_regle", "pi_prudent_0.6", "pi_agressif_1.3"]:
    for o in OBS:
        cor.append({"decision": y, "observation": o, "pearson": D[y].corr(D[o]), "spearman": D[y].corr(D[o], "spearman")})
C = pd.DataFrame(cor)
C.to_csv(OUT + "/03h_ppo_B_correlations.csv", index=False)
print("\nCORRÉLATIONS (Spearman) :\n", C.pivot(index="observation", columns="decision", values="spearman").round(2))

# régimes : gagné / perdu quand B s'éloigne de la règle (même normalisation)
q = D.vol_sp_1m_brut.quantile([1 / 3, 2 / 3]).values
D["regime_vol"] = np.where(D.vol_sp_1m_brut <= q[0], "calme", np.where(D.vol_sp_1m_brut <= q[1], "moyen", "agite"))
D["sens"] = np.where(D.mult_B > 1.005, "plus agressif", np.where(D.mult_B < 0.995, "plus prudent", "= règle"))
reg = []
for col in ["regime_vol", "sens", "alerte_cusum"]:
    for k_, g_ in D.groupby(col):
        reg.append({"regroupement": col, "groupe": k_, "mois": len(g_), "mult_moyen": g_.mult_B.mean(),
                    "somme_delta_pts": 100 * g_.delta_B_moins_regle.sum(),
                    "delta_moyen_pts_an": 1200 * g_.delta_B_moins_regle.mean(),
                    "part_mois_gagnes": (g_.delta_B_moins_regle > 0).mean()})
for an_, g_ in D.groupby(D.mois_decision.str[:4]):
    reg.append({"regroupement": "annee", "groupe": an_, "mois": len(g_), "mult_moyen": g_.mult_B.mean(),
                "somme_delta_pts": 100 * g_.delta_B_moins_regle.sum(), "delta_moyen_pts_an": 1200 * g_.delta_B_moins_regle.mean(),
                "part_mois_gagnes": (g_.delta_B_moins_regle > 0).mean()})
RG = pd.DataFrame(reg)
RG.to_csv(OUT + "/03i_ppo_B_regimes.csv", index=False)
print("\nRÉGIMES B (in-sample, politiques finales) :\n", RG.round(3).to_string(index=False))
print("seuils de volatilité (vol_sp_1m) :", q, "| total Δ pts :", 100 * D.delta_B_moins_regle.sum())

# sensibilité : une observation à la fois ±1 é.-t. sur les politiques ENTRAÎNÉES
noms5 = ["z_vol_sp_1m", "z_vix", "z_dispersion_1m", "cusum_S_sur_h", "alerte_cusum"]
O = D[noms5].values.astype(np.float32)
sd = O.std(0)
sens = []
for j, n in enumerate(noms5):
    dm = []
    for q_ in pols:
        up, dn = O.copy(), O.copy()
        up[:, j] += sd[j]
        dn[:, j] -= sd[j]
        f = lambda oo: torch.softmax(q_(torch.from_numpy(oo))[0], -1).detach().numpy() @ q_.niveaux  # noqa: E731
        dm.append((f(up) - f(dn)) / 2)
    dm = np.array(dm)                         # graines × mois : effet sur le multiplicateur de la règle
    W = np.array([q_.mu.weight.detach().numpy()[:, j] for q_ in pols])
    sens.append({"observation": n, "ecart_type_utilise": float(sd[j]), "effet_moyen_multiplicateur": dm.mean(),
                 "effet_graine_min": dm.mean(1).min(), "effet_graine_max": dm.mean(1).max(),
                 "graines_meme_signe": int((np.sign(dm.mean(1)) == np.sign(dm.mean())).sum()),
                 "effet_m_moyen": float((dm * D.m_regle.values[None, :]).mean()),
                 "W_prudent_moy": W[:, 0].mean(), "W_regle_moy": W[:, 1].mean(), "W_agressif_moy": W[:, 2].mean()})
SE = pd.DataFrame(sens)
SE.to_csv(OUT + "/03j_ppo_B_sensibilite.csv", index=False)
print("\nSENSIBILITÉ :\n", SE.round(4).to_string(index=False))
bias = np.array([q_.mu.bias.detach().numpy() for q_ in pols])
print("biais moyens (prudent, règle, agressif) :", bias.mean(0).round(3),
      "→ π au point moyen :", np.round(np.exp(bias.mean(0)) / np.exp(bias.mean(0)).sum(), 3))
# sensibilité de la règle elle-même à vol_sp_1m (+1 é.-t. brut)
vb = D.vol_sp_1m_brut.values
sdv = vb.std()
mr_up = np.minimum(1, nf.sig_c / (vb + sdv))
mr_dn = np.minimum(1, nf.sig_c / np.maximum(vb - sdv, 1e-6))
print("règle : σ_c = %.4f ; effet moyen de ±1 é.-t. de vol_sp_1m sur m_règle : %.3f" % (nf.sig_c, ((mr_up - mr_dn) / 2).mean()))

# hors échantillon : m moyen et gains par bloc (fichiers du cloud)
hb = []
for k, b in blocs_csv.items():
    for an, g_ in b.groupby("bloc"):
        pp = g_[g_.methode == "ppo"]
        hb.append({"scoreur": k, "bloc": an, "m_moy_ppo_mediane_graines": pp.m_moy.median(),
                   "m_moy_ensemble": g_[g_.methode == "ensemble"].m_moy.iloc[0],
                   "exc_ppo_median": pp.excedent_an.median(), "exc_regle": g_[g_.methode == "volatilite"].excedent_an.iloc[0],
                   "exc_scoreur": g_[g_.methode == "scoreur"].excedent_an.iloc[0],
                   "m_regle_moy_recalc": np.mean([M["regle_" + k][a][0] for a in AN[an]])})
HB = pd.DataFrame(hb)
HB.to_csv(OUT + "/03k_ppo_B_blocs_hors_echantillon.csv", index=False)
print("\nBLOCS hors échantillon (B) :\n", HB.round(4).to_string(index=False))

# ------------------------------------------------------------------ variante perdante : libre_long (GNN), hors échantillon
LL = pd.read_csv(R + "/resultats/verification/final_scores_m_gnn_d32_lin50/ppo_reduit_libre_long_mois.csv")
llp = LL[LL.regle == "ppo"]
assert set(llp.a) <= set(MO)
M["libre_long_GNN"] = {a: list(zip(g_.m, g_.c)) for a, g_ in llp.groupby("a")}
lr = LL[LL.regle == "volatilite"].set_index("a").r
lm = llp.groupby("a").agg(m_med=("m", "median"), c_med=("c", "median"), r_med=("r", "median")).reset_index()
lm["r_regle_ll"] = lm.a.map(lr)
lm = lm.merge(D[["a", "mois_decision", "regime_vol"] + OBS], on="a")
lm["delta"] = lm.r_med - lm.r_regle_ll
lm.to_csv(OUT + "/03l_libre_long_decisions_mensuelles.csv", index=False)
print("\nLIBRE_LONG : corrélations Spearman m / c :")
print(pd.DataFrame({o: [lm.m_med.corr(lm[o], "spearman"), lm.c_med.corr(lm[o], "spearman")] for o in OBS},
                   index=["m", "c"]).T.round(2))
for k_, g_ in lm.groupby([lm.mois_decision.str[:4]]):
    print(k_, "m %.2f c %.3f Δ vs règle %.2f pts" % (g_.m_med.mean(), g_.c_med.mean(), 100 * g_.delta.sum()))
for k_, g_ in lm.groupby("regime_vol"):
    print(k_, "m %.2f c %.3f Δ somme %.2f pts" % (g_.m_med.mean(), g_.c_med.mean(), 100 * g_.delta.sum()))

# ------------------------------------------------------------------ poids : part active, concentration, paris
METH = {"GNN": "GNN", "L": "L", "S": "S", "regle_GNN": "GNN", "regle_L": "L", "regle_S": "S", "B_GNN": "GNN",
        "libre_long_GNN": "GNN"}
ACT, res = {}, []
for meth, sc in METH.items():
    A = np.zeros((len(MO), p.N))
    for i, a in enumerate(MO):
        wi = w_indice(a)
        val = M[meth][a]
        if isinstance(val, list):                   # libre_long : moyenne des poids des 10 graines
            w = np.mean([poids(NOTE[sc], a, m_, c_) for m_, c_ in val], 0)
            m, c = np.median([v_[0] for v_ in val]), np.median([v_[1] for v_ in val])
            cash = 1 - w.sum()
        else:
            m, c = val
            w = poids(NOTE[sc], a, m, c)
            cash = 1 - w.sum()
        A[i] = w - wi
        ws = w / w.sum()
        top_i = np.argsort(-wi)[:10]
        res.append({"methode": meth, "mois_decision": str(p.mois[a]), "m": m, "c": c,
                    "part_active": 0.5 * (np.abs(w - wi).sum() + cash), "n_eff": 1 / (ws ** 2).sum(),
                    "n_eff_indice": 1 / (wi ** 2).sum(), "top10_modele": np.sort(w)[-10:].sum(),
                    "top10_indice": np.sort(wi)[-10:].sum(), "poids_modele_sur_top10_indice": w[top_i].sum(),
                    "n_membres": int(p.dispo[a].sum())})
    ACT[meth] = A
RS = pd.DataFrame(res)
RS.to_csv(OUT + "/03a_poids_resume_mensuel.csv", index=False)
agg = RS.groupby("methode")[["m", "c", "part_active", "n_eff", "n_eff_indice", "top10_modele", "top10_indice",
                             "poids_modele_sur_top10_indice"]].mean()
print("\nRÉSUMÉ POIDS (moyenne 85 mois) :\n", agg.round(4).to_string())
ev = RS.assign(an=RS.mois_decision.str[:4]).pivot_table(index="an", columns="methode", values="part_active")
ev.to_csv(OUT + "/03a2_part_active_par_annee.csv")
print("\nPART ACTIVE PAR ANNÉE :\n", ev.round(3).to_string())

# titres sur/sous-pondérés
tit = []
for meth, A in ACT.items():
    moy = A.mean(0)
    nm = np.array([p.dispo[a] for a in MO]).sum(0)
    sec = [FF.get(int(p.secteur[MO[-1], j]), str(p.secteur[MO[-1], j])) for j in range(p.N)]
    for sens_, idx in (("sur", np.argsort(-moy)[:20]), ("sous", np.argsort(moy)[:20])):
        for rg, j in enumerate(idx):
            wi_m = np.mean([w_indice(a)[j] for a in MO])
            tit.append({"methode": meth, "sens": sens_, "rang": rg + 1, "titre": TK[j], "secteur_ff": sec[j],
                        "ecart_moyen_pts": 100 * moy[j], "poids_indice_moyen_pct": 100 * wi_m, "mois_membre": int(nm[j])})
TT = pd.DataFrame(tit)
TT.to_csv(OUT + "/03b_titres_sur_sous_ponderes.csv", index=False)
for meth in ["GNN", "L", "S", "B_GNN", "libre_long_GNN"]:
    t = TT[TT.methode == meth]
    print("\n%s SUR :" % meth, ", ".join("%s %+.2f" % (r.titre, r.ecart_moyen_pts) for r in t[t.sens == "sur"].itertuples()))
    print("%s SOUS :" % meth, ", ".join("%s %+.2f" % (r.titre, r.ecart_moyen_pts) for r in t[t.sens == "sous"].itertuples()))

# secteurs
secr = []
for meth, A in ACT.items():
    acc = {}
    for i, a in enumerate(MO):
        for s_ in np.unique(p.secteur[a][p.dispo[a]]):
            msk = (p.secteur[a] == s_) & p.dispo[a]
            acc.setdefault(int(s_), []).append(A[i][msk].sum())
    for s_, l_ in acc.items():
        secr.append({"methode": meth, "secteur": FF.get(s_, str(s_)), "ecart_moyen_pts": 100 * np.sum(l_) / len(MO),
                     "mois_present": len(l_)})
SR = pd.DataFrame(secr)
SR.to_csv(OUT + "/03c_secteurs.csv", index=False)
for meth in ["GNN", "L", "S", "B_GNN", "libre_long_GNN"]:
    t = SR[SR.methode == meth].sort_values("ecart_moyen_pts")
    print("\n%s secteurs SOUS :" % meth, "; ".join("%s %+.2f" % (r.secteur[:30], r.ecart_moyen_pts) for r in t.head(6).itertuples()))
    print("%s secteurs SUR :" % meth, "; ".join("%s %+.2f" % (r.secteur[:30], r.ecart_moyen_pts) for r in t.tail(6)[::-1].itertuples()))

# déciles et expositions actives (é.-t. en coupe)
dc, ex_ = [], []
CARV = {"capitalisation": p.cap.astype(np.float64), **{c: F[c] for c in CAR if c != "taille"}}
for meth, A in ACT.items():
    for nomc, V in CARV.items():
        s_dec = np.zeros(10)
        expo = []
        for i, a in enumerate(MO):
            d = p.dispo[a] & np.isfinite(V[a])
            v_ = V[a][d]
            rk = pd.Series(v_).rank(pct=True).values
            de = np.minimum((rk * 10 - 1e-9).astype(int), 9)
            s_dec += np.bincount(de, weights=A[i][d], minlength=10)
            zz = (v_ - v_.mean()) / v_.std()
            if nomc == "capitalisation":
                lv = np.log(v_)
                zz = (lv - lv.mean()) / lv.std()
            expo.append((A[i][d] * zz).sum())
        for k_ in range(10):
            dc.append({"methode": meth, "caracteristique": nomc, "decile": k_ + 1, "ecart_moyen_pts": 100 * s_dec[k_] / len(MO)})
        ex_.append({"methode": meth, "caracteristique": nomc + (" (log)" if nomc == "capitalisation" else ""),
                    "exposition_active_et": np.mean(expo)})
DC = pd.DataFrame(dc)
DC.to_csv(OUT + "/03d_deciles.csv", index=False)
EX = pd.DataFrame(ex_)
EX.to_csv(OUT + "/03e_expositions_actives.csv", index=False)
print("\nDÉCILES (pts) :")
print(DC.pivot_table(index=["caracteristique", "decile"], columns="methode", values="ecart_moyen_pts").round(2).to_string())
print("\nEXPOSITIONS ACTIVES (Σ (w−wi)·z) :\n", EX.pivot(index="caracteristique", columns="methode", values="exposition_active_et").round(3).to_string())
nan_cov = {c: float(np.mean([np.isfinite(F[c][a][p.dispo[a]]).mean() for a in MO])) for c in CAR}
print("couverture des caractéristiques :", nan_cov)

# exemples concrets
exm = []
for lab, md in (("calme 2017 (tenu 2017-06)", "2017-05"), ("choc 2018-12 (tenu 2018-12)", "2018-11"),
                ("reprise 2020 (tenu 2020-08)", "2020-07")):
    a = [x for x in MO if str(p.mois[x]) == md][0]
    i = MO.index(a)
    wi = w_indice(a)
    top = np.argsort(-np.abs(ACT["GNN"][i]))[:15]
    rr = np.nan_to_num(p.ret[a])
    print("\nEXEMPLE %s : vol_sp_1m %.4f, m_règle(GNN) %.3f, m_B %.3f, m_libre_long %.2f" % (
        lab, D.set_index("a").vol_sp_1m_brut[a], M["regle_GNN"][a][0], M["B_GNN"][a][0],
        np.median([x[0] for x in M["libre_long_GNN"][a]])))
    for j in top:
        row = {"exemple": lab, "titre": TK[j], "secteur_ff": FF.get(int(p.secteur[a, j]), ""), "poids_indice_pct": 100 * wi[j],
               "rendement_mois_tenu_pct": 100 * rr[j]}
        for meth in METH:
            row["poids_%s_pct" % meth] = 100 * (wi[j] + ACT[meth][i][j])
        row["contribution_GNN_pb"] = 1e4 * ACT["GNN"][i][j] * (rr[j] - float(np.nan_to_num(p.bench[a])))
        exm.append(row)
    # synthèse du mois
    for meth in METH:
        print("  %s : part active %.3f, excédent brut du mois (w−wi)·r = %.3f %%" % (
            meth, 0.5 * np.abs(ACT[meth][i]).sum(), 100 * (ACT[meth][i] @ rr)))
EXM = pd.DataFrame(exm)
EXM.to_csv(OUT + "/03f_exemples_mois.csv", index=False)
pd.set_option("display.width", 250)
print(EXM[["exemple", "titre", "secteur_ff", "poids_indice_pct", "poids_GNN_pct", "poids_B_GNN_pct", "poids_L_pct",
           "poids_S_pct", "poids_libre_long_GNN_pct", "rendement_mois_tenu_pct", "contribution_GNN_pb"]].round(3).to_string(index=False))
print("FIN")
