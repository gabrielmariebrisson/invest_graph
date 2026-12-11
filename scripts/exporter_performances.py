"""Page de COMPARAISON DES PERFORMANCES (11/12/2026, demande de l'utilisateur : « vérifier et comparer les
performances ») : resultats/verification/performances.html, régénérée par la chaîne (scripts/chaine_reconstruction.sh)
et après chaque mesure.

Contenu (aucun mois de test ; 2021-2022 seulement recopié de validation_2021_2022.csv, lu une fois) :
1. excédent cumulé 2013-2020 des 3 scoreurs finaux et écart réplicat − S&P 500 (diagnostic_factoriel_mois.csv) ;
2. PPO + GNN en walk-forward : IR par bloc, GNN seul / règle fixe / PPO B (final_scores_*/ppo_v2_*_wf_blocs.csv) ;
3. toutes les configurations de scoreur (ablation_sources.csv) ; 4. diagnostic factoriel ; 5. PBO / DSR ;
6. construction du portefeuille ; 7. témoins ; 8. réplicat contre Vanguard (controle_vanguard_ecarts.csv) ;
9. validation 2021-2022 (lue une fois).
Couleurs : vert = positif, rouge = négatif (colonnes de rendement et d'IR seulement). Graphiques : SVG dessiné en JS
à partir des données intégrées, info-bulle au survol, étiquettes directes, tableau de données sous chaque graphique.

Usage : python scripts/exporter_performances.py
"""
import glob
import html
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

V = chemin("resultats", "verification")
SIGNEES = ("ir", "excedent", "alpha", "ic", "ecart", "IR", "Excédent", "GNN", "règle", "PPO", "CUSUM", "réplicat",
           "scoreur", "volatilite", "indice", "ensemble")
NOMS_SCOREURS = {"scores_m_gnn_d32_lin50": "GNN (d32 lin50)", "scores_m_d32_lin50_sans_voisins": "lin50 sans voisins",
                 "scores_m_d32_sans_voisins": "sans voisins"}


def _signee(c):
    c = str(c)
    return any(k in c for k in SIGNEES) and not c.endswith("_sd") and "secondes" not in c and "graines" not in c


def table(df, fmt="%.3f", pct=()):
    h = "<tr>" + "".join("<th>%s</th>" % html.escape(str(c)) for c in df.columns) + "</tr>"
    sg = [_signee(c) for c in df.columns]
    rows = []
    for r in df.itertuples(index=False):
        cells = []
        for v, s, c in zip(r, sg, df.columns):
            if isinstance(v, (float, np.floating)) and np.isfinite(v):
                cl = (" pos" if v > 0 else " neg" if v < 0 else "") if s else ""
                txt = ("%+.2f %%" % (100 * v)) if c in pct else (fmt % v)
                cells.append('<td class="num%s">%s</td>' % (cl, txt))
            else:
                cells.append("<td>%s</td>" % html.escape("" if (isinstance(v, float) and not np.isfinite(v)) else str(v)))
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return '<div class="tab"><table>' + h + "".join(rows) + "</table></div>"


def lire(nom):
    f = os.path.join(V, nom)
    return pd.read_csv(f) if os.path.exists(f) else None


def section(n, titre, corps, note=""):
    return ('<section><h2><span class="n">%d</span>%s</h2>%s%s</section>'
            % (n, html.escape(titre), ('<p class="note">%s</p>' % note) if note else "", corps))


def main():
    parts, graphes = [], []
    # 1. excédent cumulé
    d = lire("diagnostic_factoriel_mois.csv")
    if d is not None:
        series = []
        for sc, g in d.groupby("scores", sort=False):
            g = g.sort_values("mois")
            series.append({"nom": NOMS_SCOREURS.get(sc, sc), "x": g["mois"].tolist(),
                           "y": (100 * g["exc_replicat"].cumsum()).round(3).tolist()})
        g0 = d[d["scores"] == d["scores"].iloc[0]].sort_values("mois")
        series.append({"nom": "réplicat − S&P 500", "x": g0["mois"].tolist(),
                       "y": (100 * g0["replicat_moins_sp"].cumsum()).round(3).tolist()})
        graphes.append({"id": "g1", "type": "ligne", "unite": "points de %", "series": series})
        fin = pd.DataFrame([{"série": s["nom"], "excédent cumulé (points)": s["y"][-1] / 100} for s in series])
        parts.append(section(1, "Excédent cumulé sur le réplicat, 2013-2020 (scoreur seul, net de frais)",
                             '<div class="graphe" id="g1"></div>' + table(fin, pct=("excédent cumulé (points)",)),
                             "Mois de rendement 2013-07 → 2020-12, hors stress. Notes finales à 30 graines, panneau "
                             "d'AVANT la correction du flottant (les modèles ont été entraînés dessus). La courbe "
                             "« réplicat − S&P 500 » montre l'écart de notre copie de l'indice."))
    # 2. PPO walk-forward
    for f in sorted(glob.glob(os.path.join(V, "final_scores_*", "ppo_v2_*_wf_blocs.csv"))):
        t = pd.read_csv(f)
        sc = os.path.basename(os.path.dirname(f)).replace("final_", "")
        var = os.path.basename(f)[len("ppo_v2_"):-len("_wf_blocs.csv")]
        piv = t.groupby(["bloc", "methode"])["ir"].median().unstack()
        noms = {"scoreur": "GNN seul (ablation)", "volatilite": "règle fixe", "ppo_argmax": "PPO B (argmax)",
                "ppo": "PPO B (espérance)"}
        cols = [c for c in noms if c in piv.columns]
        series = [{"nom": noms[c], "x": [str(b) for b in piv.index], "y": piv[c].round(3).tolist()} for c in cols]
        gid = "g2_" + var
        graphes.append({"id": gid, "type": "points", "unite": "IR", "series": series})
        tab = piv[[c for c in list(noms) + ["cusum", "indice"] if c in piv.columns]].rename(
            columns=dict(noms, cusum="CUSUM continu", indice="réplicat d'indice"))
        tab.insert(0, "bloc", tab.index.astype(str))
        r = lire(os.path.join(os.path.basename(os.path.dirname(f)), "ppo_v2_%s_wf_resume.csv" % var))
        parts.append(section(2, "PPO + %s en walk-forward : IR par bloc (%s)" % (NOMS_SCOREURS.get(sc, sc), var),
                             '<div class="graphe" id="%s"></div>' % gid + table(tab.reset_index(drop=True), "%.2f")
                             + (table(r, "%.3f") if r is not None else ""),
                             "Médiane des graines ; le PPO n'apprend que sur les mois PASSÉS du bloc (2013-2015 : moins "
                             "de 24 mois de passé, sautés). Erreur type d'un IR sur 12 mois ≈ 1. Critère écrit avant : "
                             "battre la règle ET le scoreur sur ≥ 4 blocs sur 5."))
    # 3 à 9 : tableaux
    a = lire("ablation_sources.csv")
    if a is not None:
        a = a.rename(columns={a.columns[0]: "variante"}).sort_values("ir", ascending=False)
        parts.append(section(3, "Toutes les configurations du scoreur (walk-forward 2013-2020, moyenne par graine)",
                             table(a, pct=("excedent_an", "excedent_sd")),
                             "« _p2 » : panneau corrigé du 11/12 + embargo d'un mois. temoin_lgbm à notes BRUTES ici "
                             "(échelle minuscule) : voir la section 7 pour la mesure à notes standardisées."))
    for n, nom, titre, note, pct in (
            (4, "diagnostic_factoriel.csv", "Diagnostic factoriel (FF5 + Mom + BAB + QMJ, Newey-West)",
             "IR résiduel = alpha / écart-type résiduel ; critère écrit avant : < 0,4 → construction prioritaire.",
             ("alpha_an",)),
            (5, "surapprentissage.csv", "Sur-apprentissage : PBO (CSCV, 16 blocs) et Sharpe dégonflé",
             "PBO faible = classement stable ; DSR < 0,95 = niveau d'IR non significatif après le nombre d'essais.", ()),
            (6, "construction_m_d32_lin50_sans_voisins.csv", "Construction du portefeuille (sans réentraîner)",
             "Critère écrit avant : IR résiduel −0,15 au plus ET concentration divisée par 2.",
             ("excedent_an", "alpha_an")),
            (7, "temoins_lgbm.csv", "Témoin LightGBM (notes standardisées)", "", ()),
            (7, "temoins_bsv.csv", "Témoin linéaire de Brandt (11 caractéristiques)", "", ()),
            (8, "controle_vanguard_ecarts.csv", "Réplicat d'indice contre les vrais poids (Vanguard 500, N-PORT)",
             "Écart total = ½ Σ |poids réplicat − poids Vanguard| ; avant / après la correction du flottant.", ()),
            (9, "validation_2021_2022.csv", "Validation 2021-2022 (LUE UNE SEULE FOIS le 11/12, consommée)",
             "Recopie, aucun nouveau calcul. Toute amélioration future se jugera sur une autre période.", ())):
        t = lire(nom)
        if t is not None:
            garde = [c for c in t.columns if not c.startswith("b_") and not (c.startswith("t_") and c != "t_alpha")]
            parts.append(section(n, titre, table(t[garde], pct=pct), note))
    css = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e6e6;--pos:#e3f4e6;--neg:#fbe4e4;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--pos:#173a20;--neg:#4a1d1d;--s1:#338ced;
--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
body{margin:0}.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.45 -apple-system,Helvetica,Arial,
sans-serif;padding:24px;max-width:1200px;margin:auto}h1{font-size:22px}h2{font-size:17px;display:flex;gap:10px}
h2 .n{color:var(--text-secondary);font-weight:500}.note{color:var(--text-secondary);margin:4px 0 8px}
section{margin:28px 0}.tab{overflow-x:auto}table{border-collapse:collapse;font-size:12.5px;margin:8px 0}
th,td{border:1px solid var(--grid);padding:3px 7px}th{background:var(--surface-2);text-align:left}
td.num{text-align:right;font-variant-numeric:tabular-nums}td.pos{background:var(--pos)}td.neg{background:var(--neg)}
.graphe{position:relative;height:320px;margin:6px 0}.graphe svg{width:100%;height:100%;overflow:visible}
.bulle{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);padding:6px 8px;
font-size:12px;border-radius:4px;box-shadow:0 2px 6px rgba(0,0,0,.15);display:none;white-space:nowrap}
.leg{display:flex;gap:16px;font-size:12px;color:var(--text-secondary)}.leg i{display:inline-block;width:14px;height:3px;
margin-right:6px;vertical-align:middle;border-radius:2px}"""
    js = r"""
const C=['var(--s1)','var(--s2)','var(--s3)','var(--s4)'];
for(const G of GRAPHES){const el=document.getElementById(G.id);if(!el)continue;
 const W=el.clientWidth||900,H=300,m={l:52,r:150,t:12,b:30},ns='http://www.w3.org/2000/svg';
 const xs=G.series[0].x,n=xs.length,ys=G.series.flatMap(s=>s.y).filter(v=>v!==null);
 let y0=Math.min(0,...ys),y1=Math.max(0,...ys);const pad=(y1-y0)*0.08||1;y0-=pad;y1+=pad;
 const X=i=>m.l+(n>1?i*(W-m.l-m.r)/(n-1):(W-m.l-m.r)/2),Y=v=>m.t+(y1-v)*(H-m.t-m.b)/(y1-y0);
 const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const mk=(t,a)=>{const e=document.createElementNS(ns,t);for(const k in a)e.setAttribute(k,a[k]);svg.appendChild(e);return e};
 const nt=5;for(let k=0;k<=nt;k++){const v=y0+k*(y1-y0)/nt;mk('line',{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),stroke:'var(--grid)'});
  const t=mk('text',{x:m.l-6,y:Y(v)+4,'text-anchor':'end','font-size':11,fill:'var(--text-secondary)'});t.textContent=v.toFixed(G.type==='points'?1:0);}
 mk('line',{x1:m.l,x2:W-m.r,y1:Y(0),y2:Y(0),stroke:'var(--text-secondary)','stroke-width':1});
 const step=Math.max(1,Math.ceil(n/8));xs.forEach((x,i)=>{if(i%step===0||i===n-1){const t=mk('text',{x:X(i),y:H-8,'text-anchor':'middle','font-size':11,fill:'var(--text-secondary)'});t.textContent=x;}});
 const lab=[];G.series.forEach((s,j)=>{const d=s.y.map((v,i)=>(i?'L':'M')+X(i)+' '+Y(v)).join(' ');
  mk('path',{d,fill:'none',stroke:C[j],'stroke-width':2,'stroke-linejoin':'round'});
  if(G.type==='points')s.y.forEach((v,i)=>mk('circle',{cx:X(i),cy:Y(v),r:4.5,fill:C[j],stroke:'var(--surface-1)','stroke-width':2}));
  lab.push({y:Y(s.y[n-1]),t:s.nom+' '+s.y[n-1].toFixed(2),j});});
 lab.sort((a,b)=>a.y-b.y);for(let k=1;k<lab.length;k++)if(lab[k].y-lab[k-1].y<14)lab[k].y=lab[k-1].y+14;
 lab.forEach(l=>{const t=mk('text',{x:W-m.r+8,y:l.y+4,'font-size':11.5,fill:'var(--text-primary)'});t.textContent=l.t;
  mk('rect',{x:W-m.r+1,y:l.y-1,width:5,height:3,rx:1.5,fill:C[l.j]});});
 const cur=mk('line',{y1:m.t,y2:H-m.b,stroke:'var(--text-secondary)','stroke-dasharray':'3 3',visibility:'hidden'});
 const hit=mk('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'transparent'});
 el.appendChild(svg);const b=document.createElement('div');b.className='bulle';el.appendChild(b);
 hit.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect(),px=(e.clientX-r.left)*W/r.width;
  const i=Math.max(0,Math.min(n-1,Math.round((px-m.l)/((W-m.l-m.r)/Math.max(n-1,1)))));cur.setAttribute('x1',X(i));cur.setAttribute('x2',X(i));cur.setAttribute('visibility','visible');
  b.innerHTML='<b>'+xs[i]+'</b><br>'+G.series.map((s,j)=>`<span style="color:${C[j]}">■</span> ${s.nom} : ${s.y[i].toFixed(2)} ${G.unite}`).join('<br>');
  b.style.display='block';b.style.left=Math.min(X(i)*r.width/W+12,r.width-260)+'px';b.style.top='10px';});
 hit.addEventListener('mouseleave',()=>{b.style.display='none';cur.setAttribute('visibility','hidden');});
 const lg=document.createElement('div');lg.className='leg';lg.innerHTML=G.series.map((s,j)=>`<span><i style="background:${C[j]}"></i>${s.nom}</span>`).join('');el.after(lg);}
"""
    page = ("<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            "<title>Performances — invest_graphe</title><style>%s</style></head><body><div class='viz-root'>"
            "<h1>Comparaison des performances (walk-forward 2013-2020 ; validation 2021-2022 lue une fois)</h1>"
            "<p class='note'>Généré par scripts/exporter_performances.py. Vert = positif, rouge = négatif. IR = ratio "
            "d'information (excédent sur l'indice / erreur de suivi, annualisé). Aucun mois de test.</p>%s</div>"
            "<script>const GRAPHES=%s;%s</script></body></html>") % (css, "\n".join(parts), json.dumps(graphes), js)
    out = os.path.join(V, "performances.html")
    open(out, "w", encoding="utf-8").write(page)
    print("écrit :", out)


if __name__ == "__main__":
    main()
