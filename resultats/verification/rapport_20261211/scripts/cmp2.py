import numpy as np, pandas as pd, json
z=np.load('donnees/derive/panneau.npz', allow_pickle=True)
meta=json.load(open('donnees/derive/panneau_meta.json'))
mois=[str(m) for m in meta['mois']]; t=meta['tickers']; ti={x:i for i,x in enumerate(t)}
w=z['w_idx']; d=z['dispo']; fl=z['flottant']; cap=z['cap']; capf=z['cap_firme']
v=pd.read_csv('resultats/verification/controle_vanguard.csv'); v=v[v.mois<='2020-12']
out=[]
for m,g in v.groupby('mois'):
    a=mois.index(m); g=g.copy(); g['i']=g.ticker.map(ti); g=g.dropna(subset=['i']); g['i']=g.i.astype(int)
    g=g[d[a,g.i]]; g['wv']=g.poids_vanguard/g.poids_vanguard.sum(); g['wp']=w[a,g.i]/w[a,g.i].sum(); g['fl']=fl[a,g.i]
    # flottant implicite Vanguard : wv / part de capitalisation classe
    g['cs']=cap[a,g.i]/cap[a,g.i].sum()
    g['r']=g.wp/g.wv; g['mois']=m; out.append(g)
o=pd.concat(out)
o['grp']=pd.cut(o.fl,[0,0.6,0.8,0.9,0.99,1.01])
print(o.groupby('grp',observed=True).agg(n=('r','size'),poids_v=('wv','sum'),rapport_med=('r','median'),rapport_pondere=('wp','sum')).assign(rapport_pondere=lambda x:x.rapport_pondere/x.poids_v))
# écart total si on mettait flottant=1 partout (part de capitalisation)
for m,g in o.groupby('mois'):
    cs=g.cs/g.cs.sum()
    print(m, 'écart actuel %.2f%%  flottant=1 partout %.2f%%'%(50*np.abs(g.wp-g.wv).sum(), 50*np.abs(cs-g.wv).sum()))
print(o[o.fl<0.75].groupby('ticker').agg(fl=('fl','mean'),r=('r','mean')).sort_values('r').round(2).head(30).to_string())
