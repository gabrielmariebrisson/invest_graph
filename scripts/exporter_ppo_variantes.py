"""Page HTML des variantes du PPO (demande de l'utilisateur du 10/12/2026 : « important pour les modèles hybrides
potentiels »). Générée à partir des résultats, régénérable après chaque nouvelle variante :
- écarts annuels PPO − scoreur seul, par variante de l'ABLATION (scoreur) et par variante de PPO (PPO réduit, séries
  mensuelles resultats/verification/ecarts_mensuels_ppo_vs_scoreur.csv) ;
- verdicts du PPO v2 (resultats/verification/final_scores_*/ppo_v2_*_resume.csv), protocole 8 blocs annuels ;
- pistes pour des modèles hybrides (observations du 10/12/2026).
Aucun mois de validation ni de test : tout est sur l'entraînement 2013-2020, hors échantillon par blocs.

Usage : python scripts/exporter_ppo_variantes.py → resultats/verification/ppo_variantes.html
"""
import glob
import html
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

ORDRE = ["residuel", "sans_liq", "obs_reduite", "base", "libre", "libre_long"]
DESCR = {"residuel": "règle fixe ± 30 %", "sans_liq": "m ∈ [0,5 ; 1,5], sans liquidités",
         "obs_reduite": "4 variables (volatilité, VIX, variation du VIX, dispersion)", "base": "m ∈ [0 ; 2], liquidités",
         "libre": "m ∈ [−1 ; 4], liquidités ≤ 100 %, réseau dim 64",
         "libre_long": "comme libre, chaînes 24 mois, 600 itérations"}
PISTES = [
    ("libre_long est la pire", "−2,9 à −6,9 points/an selon le scoreur, jusqu'à −20 points certaines années : plus de "
     "liberté et plus d'apprentissage = copie du régime de la période d'apprentissage."),
    ("sans_liq et residuel sont les plus sûrs", "≈ −0,5 point/an, jamais de grosse erreur ; sans_liq est à l'équilibre "
     "avec le scoreur seul sur le GNN (0,0). Ils protègent mais ne gagnent pas : bonne BASE de sécurité pour un hybride."),
    ("libre a de bonnes années, non reproductibles", "jusqu'à +6,4 points en 2014 (régime qui ressemblait à sa période "
     "d'apprentissage), puis −3,8 en 2015 et pertes 2017-2020 : signal d'« agressivité » utile seulement s'il est "
     "filtré (vote, abstention, plafond)."),
    ("obs_reduite capte quelque chose de réel", "seul PPO meilleur que le scoreur seul plus d'un mois sur deux (52-60 %), "
     "+3,9 et +4,2 points en 2017, mais grosses pertes certains mois (juillet 2018, 2019) : peu de variables bien "
     "choisies + un garde-fou contre ses excès = piste hybride principale."),
    ("Modèles hybrides envisagés", "(1) base sûre sans_liq/residuel + correction obs_reduite plafonnée ; (2) ensemble "
     "obs_reduite + libre avec ABSTENTION (n'agir que si les deux sont d'accord, sinon la règle fixe) ; (3) chef "
     "hiérarchique (logique cyber) qui choisit entre « prudent », « règle » et « agressif » selon la volatilité et "
     "l'alerte CUSUM ; (4) hybride par scoreur (le meilleur PPO dépend du scoreur : residuel pour lin50 sans voisins, "
     "obs_reduite pour sans voisins, sans_liq pour le GNN). Toujours comparés à la règle fixe ET au scoreur seul, "
     "avec le protocole à 8 blocs et un critère écrit avant."),
]


def table(df, couleur=True):
    def cell(v):
        if isinstance(v, float):
            c = ("#e8f5e9" if v > 0 else "#ffebee" if v < 0 else "") if couleur else ""
            return '<td style="background:%s;text-align:right">%+.1f</td>' % (c, v)
        return "<td>%s</td>" % html.escape(str(v))
    h = "<tr>" + "".join("<th>%s</th>" % html.escape(str(c)) for c in df.columns) + "</tr>"
    return "<table>" + h + "".join("<tr>" + "".join(cell(v) for v in r) + "</tr>" for r in df.itertuples(index=False)) + "</table>"


COLONNES_SIGNEES = ("ir", "excedent", "alpha", "ic", "ecart", "GNN", "règle", "PPO", "CUSUM", "réplicat", "logit")


def _signee(col):
    """Colonnes de rendement / IR (colorées) ; pas les comptes, écarts-types, R², PBO, DSR, paramètres."""
    c = str(col)
    return any(k in c for k in COLONNES_SIGNEES) and not c.endswith("_sd") and "secondes" not in c


def table_num(df, fmt="%.2f"):
    h = "<tr>" + "".join("<th>%s</th>" % html.escape(str(c)) for c in df.columns) + "</tr>"
    signees = [_signee(c) for c in df.columns]

    def cell(v, sg):
        if isinstance(v, float):
            c = ("#e8f5e9" if v > 0 else "#ffebee" if v < 0 else "") if sg else ""
            return '<td style="background:%s;text-align:right">%s</td>' % (c, fmt % v)
        return "<td>%s</td>" % html.escape(str(v))
    return "<table>" + h + "".join("<tr>" + "".join(cell(v, sg) for v, sg in zip(r, signees)) + "</tr>"
                                   for r in df.itertuples(index=False)) + "</table>"


def section_11_12():
    """Résultats du 11/12/2026 : PPO + GNN en walk-forward contre l'ablation et la règle ; diagnostics du scoreur."""
    V = chemin("resultats", "verification")
    out = ["<h1>11/12/2026 — PPO + GNN en walk-forward, diagnostics du scoreur</h1>"]
    f = os.path.join(V, "final_scores_m_gnn_d32_lin50", "ppo_v2_chef_lineaire_wf_blocs.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        piv = t.groupby(["bloc", "methode"])["ir"].median().unstack()
        noms = {"scoreur": "① GNN seul (ablation)", "volatilite": "② GNN + règle fixe", "ppo": "③ GNN + PPO B (espérance)",
                "ppo_argmax": "③' GNN + PPO B (argmax)", "cusum": "CUSUM continu", "indice": "réplicat d'indice"}
        piv = piv[[c for c in noms if c in piv.columns]].rename(columns=noms)
        piv.insert(0, "bloc", piv.index.astype(str))
        out.append("<h2>PPO + GNN contre l'ablation et la règle (IR par bloc, médiane des 10 graines, apprentissage sur "
                   "le PASSÉ seul ; 2013-2015 sautés : < 24 mois de passé)</h2>" + table_num(piv.reset_index(drop=True)))
        out.append("<p><b>Lecture</b> : ③ bat ① sur 4 blocs sur 5, mais ② (la règle fixe, sans apprentissage) bat aussi ① "
                   "sur 4 blocs sur 5 ; ③ contre ② : 3 blocs sur 5 en argmax, +0,06 d'IR en moyenne (dans le bruit, "
                   "erreur type ≈ 1 par bloc). Le gain sur l'ablation vient de la règle de volatilité, pas de "
                   "l'apprentissage. Non retenu (critère : 4 blocs sur 5).</p>")
    for nom_f, titre in (("ablation_sources.csv", "Scoreurs : toutes les configurations (moyenne par graine ; "
                          "« _p2 » = panneau corrigé du 11/12 + embargo d'un mois ; temoin_lgbm ici à notes BRUTES, "
                          "voir temoins_lgbm.csv pour la mesure à notes standardisées)"),
                         ("diagnostic_factoriel.csv", "Diagnostic factoriel (FF5 + Mom + BAB + QMJ) : IR résiduel"),
                         ("surapprentissage.csv", "Sur-apprentissage : PBO (CSCV) et Sharpe dégonflé"),
                         ("construction_m_d32_lin50_sans_voisins.csv", "Construction du portefeuille (sans réentraîner)"),
                         ("temoins_lgbm.csv", "Témoin LightGBM (notes standardisées)"),
                         ("temoins_bsv.csv", "Témoin linéaire de Brandt (11 caractéristiques)")):
        g = os.path.join(V, nom_f)
        if os.path.exists(g):
            d = pd.read_csv(g)
            garde = [c for c in d.columns if not (c.startswith("t_") and c != "t_alpha") and not c.startswith("b_")]
            out.append("<h2>%s</h2>" % html.escape(titre) + table_num(d[garde].round(4), "%.3f"))
    return out


def main():
    parts = section_11_12() + ["<h1>Variantes du PPO — écarts au scoreur seul et pistes pour des modèles hybrides</h1>",
             "<p>Le <b>scoreur</b> (variante de l'ablation) choisit les actions ; le <b>PPO</b> décide combien parier "
             "selon le contexte de marché. Écart = rendement du PPO − rendement du scoreur seul (même scoreur, mêmes "
             "frais), en points de % sur l'année ; moyenne des 10 graines du PPO. Mois d'entraînement 2013-2020, "
             "chaque bloc évalué hors de l'apprentissage du PPO. Aucun mois de validation ni de test.</p>"]
    f = chemin("resultats", "verification", "ecarts_mensuels_ppo_vs_scoreur.csv")
    if os.path.exists(f):
        o = pd.read_csv(f)
        o["an"] = o["mois"].astype(str).str[:4]
        for sc, g in o.groupby("scoreur_ablation", sort=False):
            t = g.groupby(["variante_ppo", "an"])["ecart_ppo_scoreur_pts"].sum().unstack()
            t["moyenne/an"] = g.groupby("variante_ppo")["ecart_ppo_scoreur_pts"].mean() * 12
            mp = (g.assign(b=g["ecart_ppo_scoreur_pts"] > 0).groupby("variante_ppo")["b"].mean() * 100).round(0)
            t = t.reindex([v for v in ORDRE if v in t.index])
            t.insert(0, "description", [DESCR.get(v, "") for v in t.index])
            t.insert(0, "PPO", t.index)
            t["mois où le PPO fait mieux"] = ["%d %%" % mp[v] for v in t.index]
            parts.append("<h2>Scoreur (ablation) : %s</h2>" % html.escape(sc) + table(t.reset_index(drop=True)))
    lignes = []
    for fr in sorted(glob.glob(chemin("resultats", "verification", "final_scores_*", "ppo_v2_*_resume.csv"))):
        sc = os.path.basename(os.path.dirname(fr)).replace("final_scores_", "")
        var = os.path.basename(fr)[len("ppo_v2_"):-len("_resume.csv")]
        r = pd.read_csv(fr)
        x = r[r["methode"] == "ppo_median"].iloc[0]
        lignes.append({"scoreur (ablation)": sc, "PPO v2": var,
                       "blocs gagnés": "%d / %d" % (x.get("blocs_gagnes", x.get("blocs_gagnes_sur_8", 0)),
                                                    x.get("blocs", 8)),
                       "écart moyen d'IR à la règle": float(x["ecart_moyen_regle"]),
                       "retenu (5/8)": "oui" if x["retenu"] else "non"})
    if lignes:
        parts.append("<h2>PPO v2 — protocole 8 blocs annuels (verdict, critère écrit avant)</h2>"
                     + table(pd.DataFrame(lignes), couleur=True))
    parts.append("<h2>Pistes pour des modèles hybrides (observations du 10/12/2026)</h2><ul>"
                 + "".join("<li><b>%s</b> — %s</li>" % (html.escape(a), html.escape(b)) for a, b in PISTES) + "</ul>")
    page = ("<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>Variantes du PPO</title><style>"
            "body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:24px;max-width:1300px;color:#222}"
            "table{border-collapse:collapse;margin:8px 0 20px;font-size:13px}th,td{border:1px solid #ccc;padding:4px 8px}"
            "th{background:#f3f3f3}li{margin:6px 0}</style></head><body>" + "\n".join(parts) + "</body></html>")
    out = chemin("resultats", "verification", "ppo_variantes.html")
    open(out, "w", encoding="utf-8").write(page)
    print("écrit :", out)


if __name__ == "__main__":
    main()
