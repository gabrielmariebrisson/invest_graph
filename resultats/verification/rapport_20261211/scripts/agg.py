import pandas as pd, numpy as np, glob, os
os.chdir('/Users/gabrielmariebrisson/Documents/invest_graphe/resultats/verification')
e=pd.read_csv('ecarts_mensuels_ppo_vs_scoreur.csv')
assert e.mois.max()<='2020-12'
def ir(x): return x.mean()/x.std(ddof=1)*np.sqrt(12)
print("=== ecarts_mensuels (85 mois) : moyennes annualisées (x12), %/an ; IR")
for (s,v),g in e.groupby(['scoreur_ablation','variante_ppo'],sort=False):
    print(f"{s:28s} {v:12s} n={len(g)} PPO {g.r_ppo.mean()*1200:+.2f} IR {ir(g.r_ppo):.2f} | scoreur {g.r_scoreur_seul.mean()*1200:+.2f} IR {ir(g.r_scoreur_seul):.2f} | regle {g.r_regle_fixe.mean()*1200:+.2f} IR {ir(g.r_regle_fixe):.2f} | ecart_sc {g.ecart_ppo_scoreur_pts.mean()*12:+.2f} ecart_regle {g.ecart_ppo_regle_pts.mean()*12:+.2f} ; dIR_sc {ir(g.r_ppo)-ir(g.r_scoreur_seul):+.2f} dIR_regle {ir(g.r_ppo)-ir(g.r_regle_fixe):+.2f} part>sc {(g.ecart_ppo_scoreur_pts>0).mean():.0%}")
print("\n=== PPO réduit, blocs")
for f in sorted(glob.glob('final_scores_*/ppo_reduit*_blocs.csv')):
    d=pd.read_csv(f); sc=f.split('/')[0].replace('final_scores_',''); var=os.path.basename(f).replace('ppo_reduit','').replace('_blocs.csv','').strip('_') or 'base'
    for b,g in d.groupby('bloc'):
        ref={r:g[g.regle==r].iloc[0] for r in ['scoreur','volatilite','indice']}
        p=g[g.regle=='ppo']
        nb=((p.ir>ref['scoreur'].ir)&(p.ir>ref['volatilite'].ir)).sum()
        print(f"{sc:26s} {var:12s} {b} n={len(p)} PPOmed exc {p.excedent_an.median()*100:+.2f} IR {p.ir.median():+.2f} (moy exc {p.excedent_an.mean()*100:+.2f} IR {p.ir.mean():+.2f}) | sc {ref['scoreur'].excedent_an*100:+.2f}/{ref['scoreur'].ir:.2f} | regle {ref['volatilite'].excedent_an*100:+.2f}/{ref['volatilite'].ir:.2f} | indice {ref['indice'].excedent_an*100:+.2f}/{ref['indice'].ir:.2f} | gagnes {nb}/10 | m {p.m_moy.mean():.2f}")
print("\n=== PPO v2")
for f in sorted(glob.glob('final_scores_*/ppo_v2_*_blocs.csv')):
    d=pd.read_csv(f); sc=f.split('/')[0].replace('final_scores_',''); var=os.path.basename(f).replace('ppo_v2_','').replace('_blocs.csv','')
    r=pd.read_csv(f.replace('_blocs','_resume'))
    rows=[]
    for b,g in d.groupby('bloc'):
        x={m:g[g.methode==m] for m in g.methode.unique()}
        row={'bloc':b,'ppo_ir':x['ppo'].ir.median(),'sc_ir':x['scoreur'].ir.iloc[0],'vol_ir':x['volatilite'].ir.iloc[0],'idx_ir':x['indice'].ir.iloc[0]}
        if 'ensemble' in x: row['ens_ir']=x['ensemble'].ir.iloc[0]
        if 'cusum' in x: row['cusum_ir']=x['cusum'].ir.iloc[0]
        if 'excedent_an' in d:
            row.update(ppo_ex=x['ppo'].excedent_an.median(),sc_ex=x['scoreur'].excedent_an.iloc[0],vol_ex=x['volatilite'].excedent_an.iloc[0],idx_ex=x['indice'].excedent_an.iloc[0])
            if 'ensemble' in x: row['ens_ex']=x['ensemble'].excedent_an.iloc[0]
            if 'cusum' in x: row['cusum_ex']=x['cusum'].excedent_an.iloc[0]
        rows.append(row)
    R=pd.DataFrame(rows); m=R.mean()
    s=f"{sc:26s} {var:16s} IRmoy8: ppo {m.ppo_ir:+.3f} sc {m.sc_ir:+.3f} vol {m.vol_ir:+.3f} idx {m.idx_ir:+.3f}"
    if 'ens_ir' in m: s+=f" ens {m.ens_ir:+.3f}"
    if 'cusum_ir' in m: s+=f" cusum {m.cusum_ir:+.3f}"
    s+=f" | dIR ppo-sc {m.ppo_ir-m.sc_ir:+.3f} ppo-vol {m.ppo_ir-m.vol_ir:+.3f}"
    if 'ppo_ex' in m: s+=f" | EX: ppo {m.ppo_ex*100:+.2f} sc {m.sc_ex*100:+.2f} vol {m.vol_ex*100:+.2f} idx {m.idx_ex*100:+.2f} ens {m.get('ens_ex',np.nan)*100:+.2f} cusum {m.get('cusum_ex',np.nan)*100:+.2f} ; ppo-sc {(m.ppo_ex-m.sc_ex)*100:+.2f} ppo-vol {(m.ppo_ex-m.vol_ex)*100:+.2f}"
    print(s)
    print("     resume:", r.round(4).to_dict("records"))
