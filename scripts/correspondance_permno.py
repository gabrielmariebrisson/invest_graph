"""C4 : correspondance PERMNO (CRSP, clé d'OSAP et de KPSS) ↔ ticker, par les séries de momentum.

Aucune table PERMNO ↔ CIK n'est publique. OSAP publie, par PERMNO et par mois, Mom6m et Mom12m calculés à partir
des rendements CRSP. On recalcule ces momentums à partir de nos cours (Yahoo, Tiingo) et on associe à chaque ticker
le PERMNO dont la série est la plus corrélée, seulement si :
- au moins 24 mois en commun ;
- corrélation ≥ 0,98 ;
- écart avec le 2e meilleur PERMNO ≥ 0,02 (sinon : classes d'actions si corr ≥ 0,9999, ambigu autrement).
1. Calibration : on choisit la définition (horizon n, décalage k) qui reproduit le mieux Apple (14593) et Microsoft
   (10107), dont les PERMNO sont connus.
2. Rapprochement de tous les tickers, puis contrôle : Apple et Microsoft doivent retomber sur leur PERMNO.
Sortie : donnees/derive/permno_ticker.csv (ticker, permno, corr, n_mois, second, statut)
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

DEBUT, FIN = 199901, 202512


def prix_mensuels():
    """Clôture ajustée de fin de mois par entité du panneau : Yahoo (depuis 1999) + séries Tiingo validées
    (clé « T:<symbole> », coupées au mois du suffixe pour les tickers repris)."""
    from ig import charger_config
    from ig.donnees import prix, tiingo
    cfg = charger_config()
    y = prix.charger_actions(chemin(cfg["donnees"]["prix"]))[["date", "ticker", "c"]]
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    t, _, _ = tiingo.charger_valides(u)
    y = pd.concat([y, t[["date", "ticker", "c"]]])
    y["mois"] = pd.to_datetime(y["date"]).dt.to_period("M")
    return y.sort_values("date").groupby(["ticker", "mois"])["c"].last().unstack(0)


def osap():
    t = pq.read_table(chemin("donnees", "brut", "osap", "Firm Level Characteristics", "Predictors.parquet"),
                      columns=["permno", "yyyymm", "Mom6m", "Mom12m"]).to_pandas()
    t = t[(t["yyyymm"] >= DEBUT) & (t["yyyymm"] <= FIN)]
    t["mois"] = pd.PeriodIndex(t["yyyymm"].astype(str), freq="M")
    return t.pivot_table(index="mois", columns="permno", values="Mom12m"), \
        t.pivot_table(index="mois", columns="permno", values="Mom6m")


def mom(P, n, k):
    """P(t−k)/P(t−k−n) − 1."""
    return P.shift(k) / P.shift(k + n) - 1


def corr_cols(A, B, min_n=24):
    """Corrélations de Pearson entre chaque colonne de A [T,a] et de B [T,b], sur les mois communs."""
    a, b = A.values, B.values
    ma, mb = np.isfinite(a), np.isfinite(b)
    a0, b0 = np.where(ma, a, 0.0), np.where(mb, b, 0.0)
    n = ma.astype(float).T @ mb.astype(float)
    sa = a0.T @ mb
    sb = ma.astype(float).T @ b0
    sab = a0.T @ b0
    saa = (a0 ** 2).T @ mb
    sbb = ma.astype(float).T @ (b0 ** 2)
    with np.errstate(all="ignore"):
        cov = sab - sa * sb / n
        va = saa - sa ** 2 / n
        vb = sbb - sb ** 2 / n
        c = cov / np.sqrt(va * vb)
    c[n < min_n] = np.nan
    return c, n


def main():
    P = prix_mensuels()
    M12, M6 = osap()
    idx = M12.index.intersection(P.index)
    P = P.reindex(pd.period_range(idx.min() - 14, idx.max(), freq="M"))
    # 1. calibration sur Apple et Microsoft
    ref = {"AAPL": 14593, "MSFT": 10107}
    best = None
    # calibration sur Mom12m seulement (horizon 11 ou 12 mois) ; la fenêtre de Mom6m s'en déduit (n − 6).
    # NB : tester aussi les horizons courts crée des ex æquo (5 mois contre Mom6m vaut aussi 1,0000).
    for n in (11, 12):
        for k in (0, 1, 2):
            cible = M12
            s = mom(P[list(ref)], n, k).reindex(idx)
            c = np.mean([s[t].corr(cible.reindex(idx)[p]) for t, p in ref.items()])
            print("  calibration n=%d k=%d : corr moyenne %.4f" % (n, k, c), flush=True)
            if best is None or c > best[0]:
                best = (c, n, k)
    _, n12, k = best
    n6 = n12 - 6
    print("définition retenue : momentum sur %d mois, décalage %d" % (n12, k), flush=True)
    S12 = mom(P, n12, k).reindex(idx)
    S6 = mom(P, n6, k).reindex(idx)
    A = pd.concat([S12, S6])                      # deux séries empilées : plus discriminant
    B = pd.concat([M12.reindex(idx), M6.reindex(idx)])
    B = B.loc[:, B.notna().sum() >= 24]
    lignes = []
    pas = 200
    for i in range(0, A.shape[1], pas):
        c, nn = corr_cols(A.iloc[:, i:i + pas], B)
        for j, t in enumerate(A.columns[i:i + pas]):
            row = c[j]
            if not np.isfinite(row).any():
                lignes.append((t, None, np.nan, 0, np.nan, "aucun recouvrement"))
                continue
            o = np.argsort(-np.nan_to_num(row, nan=-9))
            c1, c2 = row[o[0]], row[o[1]] if len(o) > 1 else np.nan
            if c1 >= 0.98 and nn[j, o[0]] >= 24 and (not np.isfinite(c2) or c1 - c2 >= 0.02):
                statut = "ok"
            elif c1 >= 0.9999 and nn[j, o[0]] >= 24 and c1 - c2 >= 0.0002:
                # deux séries presque identiques : classes d'actions d'une même société (BRK.A / BRK.B) ;
                # on garde la meilleure, à confirmer par le nom à l'intégration
                statut = "ok_classe"
            else:
                statut = "ambigu" if c1 >= 0.98 else "faible"
            cands = ";".join(str(int(B.columns[q])) for q in o[:3] if np.isfinite(row[q]) and row[q] >= 0.9)
            lignes.append((t, int(B.columns[o[0]]), float(c1), int(nn[j, o[0]]), float(c2), statut, cands))
    df = pd.DataFrame(lignes, columns=["ticker", "permno", "corr", "n_obs", "second", "statut", "candidats"])
    df = lever_ambiguites(df)
    df.to_csv(chemin("donnees", "derive", "permno_ticker.csv"), index=False)
    print(df["statut"].value_counts().to_dict(), flush=True)
    for t, p in ref.items():
        r = df[df["ticker"] == t].iloc[0]
        print("  contrôle %s : PERMNO trouvé %s (attendu %d), corr %.4f, statut %s" % (t, r["permno"], p, r["corr"], r["statut"]))


def lever_ambiguites(df):
    """Ambigu (deux PERMNO aux tendances presque identiques : classes d'actions, codes successifs d'une même société)
    → on garde le candidat dont le PRIX trimestriel CRSP (base BCS) concorde avec notre cours brut à 5 % près sur au
    moins 80 % des trimestres communs, s'il est le seul (audit v5 N3 : Aetna, Discovery perdaient leurs 13F)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from controle_cours_crsp import cours_bruts_toutes
    o = pd.read_parquet(chemin("donnees", "brut", "bcs_13f", "out_scrape.parquet"),
                        columns=["rdate", "permno", "prc"]).drop_duplicates(["rdate", "permno"])
    o["rdate"] = pd.to_datetime(o["rdate"].astype(str), format="%Y%m%d")
    o = o[o["prc"].abs() > 0]
    crsp = o.pivot(index="rdate", columns="permno", values="prc").abs()
    cb = cours_bruts_toutes()
    n_leve = 0
    for k in df.index[df["statut"].isin(["ambigu", "faible"]) & (df["corr"] >= 0.9)]:
        s_ = cb.get(df.at[k, "ticker"])
        if s_ is None or not isinstance(df.at[k, "candidats"], str):
            continue
        bons = []
        for pm in [int(x) for x in df.at[k, "candidats"].split(";") if x]:
            if pm not in crsp:
                continue
            c_ = crsp[pm].dropna()
            nos = s_.reindex(c_.index, method="ffill", tolerance=pd.Timedelta(days=6))
            ok = nos.notna() & (nos > 0)
            bon_ = np.abs(np.log(nos[ok] / c_[ok])) < np.log(1.05)
            if ok.sum() >= 4 and bon_.mean() >= 0.8:
                bons.append((int(bon_.sum()), pm))
        if bons:
            # plusieurs codes passent (deux codes successifs d'une même société, Aetna) : le plus de trimestres concordants
            bons.sort(reverse=True)
            df.at[k, "permno"], df.at[k, "statut"] = bons[0][1], "ok_prix"
            n_leve += 1
    print("ambiguïtés levées par le prix CRSP : %d" % n_leve, flush=True)
    return df


if __name__ == "__main__":
    main()
