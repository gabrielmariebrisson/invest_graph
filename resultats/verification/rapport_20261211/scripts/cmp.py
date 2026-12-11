import numpy as np, pandas as pd, json
z=np.load('donnees/derive/panneau.npz', allow_pickle=True)
meta=json.load(open('donnees/derive/panneau_meta.json'))
mois=[str(m) for m in meta['mois']]; t=meta['tickers']; ti={x:i for i,x in enumerate(t)}
w=z['w_idx']; d=z['dispo']; cap=z['cap']; fl=z['flottant']; capf=z['cap_firme']
v=pd.read_csv('resultats/verification/controle_vanguard.csv'); v=v[v.mois<='2020-12']
rows=[]
for m,g in v.groupby('mois'):
    a=mois.index(m); g=g.copy(); g['i']=g.ticker.map(ti)
    miss=g[g.i.isna()]
    g=g.dropna(subset=['i']); g['i']=g.i.astype(int)
    g['wp']=w[a,g.i]; g['ok']=d[a,g.i]; g['fl']=fl[a,g.i]
    gv=g[g.ok]
    wv=gv.poids_vanguard/gv.poids_vanguard.sum(); wp=gv.wp/gv.wp.sum()
    gv=gv.assign(wv=wv, wpn=wp, ecart=wp-wv)
    big=gv.sort_values('wv',ascending=False)
    top10v=big.wv.head(10).sum(); top10p=big.wpn.head(10).sum()
    # poids par décile de taille Vanguard
    print(f"{m}: vanguard non rattaché {miss.poids_vanguard.sum()*100:.2f}% ({len(miss)}), hors dispo {g[~g.ok].poids_vanguard.sum()*100:.2f}%, membres panneau dispo {d[a].sum()}, poids panneau sans vanguard {w[a][d[a]].sum()-g[g.ok].wp.sum():.4f}")
    print(f"   écart total {0.5*np.abs(gv.ecart).sum()*100:.2f}%  top10 V {top10v*100:.2f}% P {top10p*100:.2f}%  corr {np.corrcoef(wv,wp)[0,1]:.4f}")
    print(big.head(12)[['ticker','wv','wpn','ecart','fl']].assign(wv=lambda x:x.wv*100,wpn=lambda x:x.wpn*100,ecart=lambda x:x.ecart*100).round(3).to_string(index=False))
    print(gv.reindex(gv.ecart.abs().sort_values(ascending=False).index).head(10)[['ticker','wv','wpn','ecart','fl']].assign(wv=lambda x:x.wv*100,wpn=lambda x:x.wpn*100,ecart=lambda x:x.ecart*100).round(3).to_string(index=False))
print("=== poids panneau non présents dans le CSV Vanguard")
for m,g in v.groupby('mois'):
    a=mois.index(m); s=set(g.ticker)
    idx=[i for i in np.where(d[a])[0] if t[i] not in s]
    l=sorted(((w[a,i],t[i],fl[a,i]) for i in idx), reverse=True)
    print(m, round(sum(x[0] for x in l)*100,2), [(x[1],round(x[0]*100,3),round(float(x[2]),2)) for x in l[:12]])
