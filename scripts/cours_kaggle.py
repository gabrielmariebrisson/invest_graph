"""Cours des membres radiés restés sans série, tirés de trois jeux Kaggle (téléchargés par l'utilisateur, 29/11/2026) :
- huge_marjanovic/Stocks/<sym>.us.txt : « Huge Stock Market Dataset » (actions cotées fin 2017, historique complet,
  clôtures ajustées des splits ET des dividendes) → rendements totaux ;
- nyse_dgawlik/prices.csv (bruts) et prices-split-adjusted.csv : membres du S&P 500 en 2016, 2010 → 2016 ;
  securities.csv donne le CIK de chaque symbole ;
- sp500_5ans_camnugent/all_stocks_5yr.csv : membres du S&P 500 début 2018, 2013-02 → 2018-02, bruts ;
- nasdaq_wiki/WIKI_PRICES.csv (Nasdaq Data Link WIKI/PRICES, figé 2018-03, radiés inclus, plan/10 E9 ; hors Kaggle,
  clé de l'utilisateur, 08/12/2026) : clôtures ajustées des splits ET des dividendes (adj_close) + clôtures brutes.

Un symbole peut avoir été réutilisé par une autre société (Yahoo range Dow Chemical sous « DD », Tyco sous « JCI ») :
une série n'est retenue que si son IDENTITÉ est établie, par l'une des règles :
 (a) CIK : le symbole a, dans securities.csv (dgawlik), le CIK du membre ;
 (b) CUSIP 13F : les variations trimestrielles de la série suivent celles du cours 13F (donnees/derive/cours_13f.parquet)
     d'un CUSIP dont l'émetteur (NAMEOFISSUER des 13F SEC) porte le nom SEC actuel ou ancien du membre :
     ≥ 4 trimestres, écart médian < 1,5 %, 85 % des trimestres à moins de 4 % (on compare des variations, pas des
     niveaux : les cours « Huge » sont ajustés des dividendes) ;
 (c) recoupement : rendements quotidiens corrélés à > 0,98 sur ≥ 250 séances avec une série déjà retenue (a/b).
Assemblage par membre, sur la période d'appartenance ± 400 jours : rendement total = « Huge » en priorité (dividendes),
puis WIKI (dividendes), puis dgawlik ajusté des splits, puis camnugent ; segments chaînés au premier jour commun. Cours nominal (pour la
capitalisation par les actions SEC) : cours bruts (dgawlik, camnugent) quand ils existent, sinon clôture ajustée ×
(cours 13F / clôture) du dernier trimestre connu ; facteur de split du jour déduit de l'écart entre les deux.
Sortie : donnees/derive/prix_kaggle.parquet (date, ticker « K:<symbole> », o, c, cs, v, split) et
donnees/derive/kaggle_valides.csv (symbole, source, regle, detail, jours).
Usage : python scripts/cours_kaggle.py
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import tiingo  # noqa: E402
from ig.donnees.univers import base_symbole  # noqa: E402
from fnspid_valides import meme_nom, noms_cusip, noms_membre  # noqa: E402

K = chemin("donnees", "brut", "kaggle_prix")
# distributions exceptionnelles en espèces absentes des clôtures ajustées (contrôle des rendements quotidiens > 20 %) :
# symbole → (date, $ par action). CCE 2010-10-04 : Coca-Cola reprend l'activité nord-américaine, 10 $ + nouvelle CCE.
DISTRIBUTIONS = {"CCE": ("2010-10-04", 10.0)}
# sociétés disparues dont le symbole a été REPRIS par une autre (donnees/brut/sp500/symboles_dates.csv) : entité propre,
# série lue sous l'ancien symbole dans les jeux Kaggle (figés avant la reprise). 21st Century Fox = ancienne News Corp
# (CIK 1308161, ancien nom NEWS CORP) : FOXA / FOX jusqu'au 19/03/2019, puis nouvelle Fox Corp (CIK 1754301).
EXPLICITES = {"TFCFA-201903": {"fichier": "FOXA", "cik": 1308161, "premier": "2004-12-20", "dernier": "2019-03-19"},
              # plan/10 E18 : Dean Foods, sans CIK dans l'univers ; ses lignes 13F n'ont presque toujours qu'un
              # déclarant (n = 1, écarté par la règle n ≥ 2) : CUSIP accepté avec n ≥ 1 POUR CE SEUL membre
              # (30 trimestres, écart médian 0,01 % mesuré le 30/11) ; l'accord 13F reste exigé
              "DF": {"fichier": "DF", "cik": 931336, "premier": "2006-04-03", "dernier": "2013-05-17",
                     "cusip_n1": "24237010"}}


def charger_wiki(symboles):
    """{SYMBOLE: DataFrame} de WIKI pour les seuls symboles demandés (« BRK_B » → « BRK-B »). Vide si absent."""
    f = chemin("donnees", "brut", "nasdaq_wiki", "WIKI_PRICES.csv")
    if not os.path.exists(f) or not symboles:
        return {}
    import duckdb
    con = duckdb.connect()
    con.execute("create temp table q as select unnest(?) s", [sorted(symboles)])
    w = con.execute("select replace(upper(ticker), '_', '-') s, date::timestamp date, adj_open, adj_close, close, "
                    "\"ex-dividend\" dv, split_ratio sp, adj_volume from read_csv_auto(?) "
                    "where replace(upper(ticker), '_', '-') in (select s from q) order by 1, 2", [f]).df()
    out = {}
    for k, g in w.groupby("s"):
        out[k] = corriger_ajustement_wiki(g.reset_index(drop=True))
    return out


def corriger_ajustement_wiki(g):
    """adj_close de WIKI est faux certains jours de distribution exceptionnelle (CVC 2011-07-01, scission AMC
    Networks : +40 % au lieu de (25,96 + 10,875) / 36,21 − 1 = +1,7 % ; HOT 2006-04-10 : +23 % au lieu de −0,6 %).
    Les jours de dividende SANS split où le rendement ajusté s'écarte de plus de 2 % du rendement recalculé
    (cours + dividende) / cours de la veille, on garde le rendement recalculé ; ailleurs adj_close (le cours brut a des
    splits non signalés : DNB 1996). Série rechaînée, dernier jour inchangé. adj_open manquant → clôture."""
    r = g["adj_close"].pct_change()
    rc = (g["close"] + g["dv"]) * g["sp"] / g["close"].shift() - 1
    faux = (g["dv"] > 0) & (g["sp"] == 1) & ((r - rc).abs() > 0.02) & rc.notna()
    g = g.copy()
    g["corrige"] = faux
    if faux.any():
        r = r.where(~faux, rc).fillna(0.0)
        c = (1 + r).cumprod()
        c = c * g["adj_close"].iloc[-1] / c.iloc[-1]
        g["adj_open"] = g["adj_open"] * c / g["adj_close"]
        g["adj_close"] = c
    g["adj_open"] = g["adj_open"].fillna(g["adj_close"])
    return g


def charger_johnbrick(symboles):
    """{SYMBOLE complet: DataFrame} du jeu Johnbrick123/sp500-data (plan/10 E25, 08/12/2026 ; donnees/brut/johnbrick_sp500,
    sans licence déclarée, une partie des cours vient de CRSP : usage de recherche local seulement). Le jeu nomme les
    radiés comme nous (« JCI-201609 »). adj_close = ajusté splits + dividendes ; close brut sauf source Yahoo (déjà
    ajustée des splits) → cours nominal NaN pour Yahoo."""
    f = chemin("donnees", "brut", "johnbrick_sp500", "prices.parquet")
    if not os.path.exists(f) or not symboles:
        return {}
    import duckdb
    con = duckdb.connect()
    con.execute("SET memory_limit='700MB'")
    con.execute("create temp table q as select unnest(?) s", [sorted(symboles)])
    w = con.execute("select upper(replace(ticker, '.', '-')) s, date::timestamp date, open, close, adj_close, volume, "
                    "source from read_parquet(?) where upper(replace(ticker, '.', '-')) in (select s from q) "
                    "and adj_close > 0 order by 1, 2", [f]).df()
    return {k: g.reset_index(drop=True) for k, g in w.groupby("s")}


def series_candidates(sym_bas, dg_adj, dg_brut, cn, wk=None, jb=None):
    """{source: DataFrame(date, o, c (rendement), brut (nominal ou NaN), v)} pour un symbole."""
    out = {}
    f = os.path.join(K, "huge_marjanovic", "Stocks", sym_bas.lower() + ".us.txt")
    if os.path.exists(f) and os.path.getsize(f) > 0:
        d = pd.read_csv(f)
        d = pd.DataFrame({"date": pd.to_datetime(d["Date"]), "o": d["Open"], "c": d["Close"], "brut": np.nan,
                          "v": d["Volume"]})
        out["huge"] = d[d["c"] > 0]
    s = sym_bas.upper()
    if jb is not None and len(jb):
        fac = jb["adj_close"] / jb["close"].where(jb["close"] > 0)
        # CRSP ne donne pas l'ouverture : clôture ajustée à la place (sinon le titre manque du tableau des ouvertures)
        out["johnbrick"] = pd.DataFrame({"date": jb["date"], "o": (jb["open"] * fac).fillna(jb["adj_close"]),
                                         "c": jb["adj_close"],
                                         "brut": jb["close"].where(~jb["source"].str.startswith("yahoo")),
                                         "v": jb["volume"]}).query("c > 0")
    if wk and s in wk:
        a = wk[s]
        out["wiki"] = pd.DataFrame({"date": a["date"], "o": a["adj_open"], "c": a["adj_close"], "brut": a["close"],
                                    "v": a["adj_volume"]}).query("c > 0")
    if s in dg_adj:
        a, b = dg_adj[s], dg_brut.get(s)
        d = pd.DataFrame({"date": a["date"], "o": a["open"], "c": a["close"], "v": a["volume"]})
        d["brut"] = b.set_index("date")["close"].reindex(d["date"]).values if b is not None else np.nan
        out["dgawlik"] = d[d["c"] > 0]
    if s in cn:
        a = cn[s]
        out["camnugent"] = pd.DataFrame({"date": a["date"], "o": a["open"], "c": a["close"], "brut": a["close"],
                                         "v": a["volume"]}).query("c > 0")
    return {k: v.sort_values("date").drop_duplicates("date").reset_index(drop=True) for k, v in out.items()}


def accord_13f(d, ref13, cus, premier, dernier):
    """Variations trimestrielles de la série et du cours 13F du CUSIP : (ok, trimestres, écart médian)."""
    q = ref13.index[(ref13.index >= premier) & (ref13.index <= dernier)]
    s = np.log(d.set_index("date")["c"].reindex(q, method="ffill", tolerance=pd.Timedelta(days=6)))
    r = ref13.loc[q, cus]
    ds, dr = s.diff(), r.diff()
    ok = ds.notna() & dr.notna()
    if ok.sum() < 4:
        return False, int(ok.sum()), np.nan
    e = (ds[ok] - dr[ok]).abs()
    return bool(e.median() < np.log(1.015) and (e < np.log(1.04)).mean() >= 0.85), int(ok.sum()), float(e.median())


def correlation(d1, d2):
    a = d1.set_index("date")["c"]
    b = d2.set_index("date")["c"]
    j = a.index.intersection(b.index)
    if len(j) < 250:
        return 0.0, len(j)
    ra, rb = np.log(a[j]).diff().dropna(), np.log(b[j]).diff().dropna()
    return float(np.corrcoef(ra, rb)[0, 1]), len(j)


def assembler(segs):
    """Rendement total chaîné par priorité : chaque source comble les dates non couvertes par les précédentes."""
    base = None
    for d in segs:
        d = d.set_index("date")
        if base is None:
            base = d.copy()
            continue
        nouv = d.index.difference(base.index)
        if not len(nouv):
            continue
        j = base.index.intersection(d.index)
        if not len(j):
            continue                                   # pas de jour commun : on ne chaîne pas à l'aveugle
        # raccord au jour commun le plus PROCHE de chaque date ajoutée (le précédent, sinon le suivant) : deux séries
        # ajustées des dividendes à des dates différentes n'ont pas un rapport constant ; une médiane sur tous les
        # jours communs crée un saut au raccord (STI 2017-11-13 : +10,4 % au lieu de +0,95 %, catalogue 08/12/2026)
        rap = (base.loc[j, "c"] / d.loc[j, "c"]).sort_index()
        fac = rap.reindex(rap.index.union(nouv)).ffill().bfill().reindex(nouv)
        ajout = d.loc[nouv].copy()
        ajout["c"] *= fac.values
        ajout["o"] *= fac.values
        base = pd.concat([base, ajout]).sort_index()
    return base.reset_index()


def main():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    _, sym2t, _ = tiingo.charger_valides(u)
    fv = pd.read_csv(chemin("donnees", "derive", "fnspid_valides.csv"))
    deja = set(fv.loc[fv["statut"] == "valide", "symbole"])
    # membres réellement sans cours dans le panneau (absences_membres.csv), quel que soit leur mode (« renomme » :
    # Chesapeake, dont le nouveau symbole ne couvre que l'après-faillite)
    ab = pd.read_csv(chemin("donnees", "derive", "absences_membres.csv"))
    sans = set(ab.loc[ab["cause"] == "aucune_serie_de_cours", "symbole"])
    # liste STABLE : absences_membres.csv est régénéré par le panneau AVEC prix_kaggle (un membre comblé n'y est plus
    # absent) ; sans mémoire, la passe suivante le perdrait (Chesapeake, Ensco). Les candidats ne font que s'ajouter.
    fc = chemin("donnees", "derive", "kaggle_candidats.csv")
    if os.path.exists(fc):
        sans |= set(pd.read_csv(fc)["symbole"])
    pd.DataFrame({"symbole": sorted(sans)}).to_csv(fc, index=False)
    m = u[~u["symbole"].isin(set(EXPLICITES)) & (u["symbole"].isin(sans) | ((u["mode"] == "sans_cours") & ~u["symbole"].isin(set(sym2t))))
          & ~u["symbole"].isin(deja)].copy()
    m = pd.concat([m, pd.DataFrame([{"symbole": s_, "cik": float(v["cik"]), "premier": pd.Timestamp(v["premier"]),
                                     "dernier": pd.Timestamp(v["dernier"]), "mode": "explicite"}
                                    for s_, v in EXPLICITES.items()])], ignore_index=True)
    print("membres sans cours à traiter : %d" % len(m), flush=True)
    wk = charger_wiki({(EXPLICITES[s_]["fichier"] if s_ in EXPLICITES else base_symbole(s_).replace(".", "-")).upper()
                       for s_ in m["symbole"]})
    jbk = charger_johnbrick({s_.replace(".", "-").upper() for s_ in m["symbole"]})
    print("symboles présents dans Johnbrick : %d" % len(jbk), flush=True)
    print("symboles présents dans WIKI : %d (jours de distribution corrigés : %d)"
          % (len(wk), sum(int(g["corrige"].sum()) for g in wk.values())), flush=True)
    dg_adj = {s: g for s, g in pd.read_csv(os.path.join(K, "nyse_dgawlik", "prices-split-adjusted.csv"),
                                            parse_dates=["date"]).groupby("symbol")}
    dg_brut = {s: g for s, g in pd.read_csv(os.path.join(K, "nyse_dgawlik", "prices.csv"),
                                             parse_dates=["date"]).groupby("symbol")}
    sec = pd.read_csv(os.path.join(K, "nyse_dgawlik", "securities.csv"), dtype={"CIK": str})
    cik_dg = {r["Ticker symbol"].upper(): int(r["CIK"]) for _, r in sec.iterrows() if str(r["CIK"]).isdigit()}
    cn = {s.upper(): g for s, g in pd.read_csv(os.path.join(K, "sp500_5ans_camnugent", "all_stocks_5yr.csv"),
                                                parse_dates=["date"]).groupby("Name")}
    c13 = pd.read_parquet(chemin("donnees", "derive", "cours_13f.parquet"))
    c13 = c13[(c13["cours_13f"] > 0) & (c13["n"] >= 2)]
    ref13 = np.log(c13.pivot_table(index="rdate", columns="cusip8", values="cours_13f", aggfunc="first"))
    ref13.index = pd.to_datetime(ref13.index)
    # référence PROPRE aux exceptions n ≥ 1 (E18) : ajouter leurs dates à ref13 couperait les variations des autres
    tout13 = pd.read_parquet(chemin("donnees", "derive", "cours_13f.parquet"))
    ref_n1 = {}
    for v_ in EXPLICITES.values():
        if "cusip_n1" in v_:
            x = tout13[(tout13["cusip8"] == v_["cusip_n1"]) & (tout13["cours_13f"] > 0)]
            ref_n1[v_["cusip_n1"]] = np.log(x.groupby(pd.to_datetime(x["rdate"]))["cours_13f"].first()).to_frame(
                v_["cusip_n1"])
    ncu = noms_cusip()
    z_sub = zipfile.ZipFile(chemin("donnees", "brut", "sec", "submissions.zip"))
    so = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    noms_sortie = {r_.symbole: (r_.nom_sec, r_.nom_wiki) for r_ in so.itertuples()}
    # radiés sans CIK dans l'univers : CIK de sorties_index.csv (sans lui, aucun nom SEC → aucun CUSIP 13F ; Chubb
    # CB-201601 n'était pas validé alors que son CUSIP 17123210 concorde ; E25, 09/12/2026)
    cik_sortie = {r_.symbole: int(r_.cik) for r_ in so.itertuples() if pd.notna(r_.cik)}
    lignes, sorties = [], []
    for r in m.itertuples():
        b = EXPLICITES[r.symbole]["fichier"] if r.symbole in EXPLICITES else base_symbole(r.symbole).replace(".", "-")
        cand = series_candidates(b, dg_adj, dg_brut, cn, wk, jbk.get(r.symbole.replace(".", "-").upper()))
        if not cand:
            continue
        lo, hi = r.premier - pd.Timedelta(days=400), r.dernier + pd.Timedelta(days=5)
        cand = {k: v[(v["date"] >= lo) & (v["date"] <= hi)] for k, v in cand.items()}
        cand = {k: v for k, v in cand.items() if len(v) > 20}
        if not cand:
            continue
        cik = int(r.cik) if pd.notna(r.cik) else cik_sortie.get(r.symbole)
        noms = noms_membre(cik, z_sub, noms_sortie.get(r.symbole, ())) if cik else \
            [x for x in noms_sortie.get(r.symbole, ()) if isinstance(x, str)]
        cus_noms = [c for c, ns in ncu.items() if c in ref13.columns and any(meme_nom(a, n) for a in ns for n in noms)]
        if r.symbole in EXPLICITES and "cusip_n1" in EXPLICITES[r.symbole]:
            cus_noms = [EXPLICITES[r.symbole]["cusip_n1"]]
        bons, cus_ok = {}, None
        cus_de = {}
        for k, d in cand.items():
            if k == "dgawlik" and cik and cik_dg.get(b.upper()) == cik:
                bons[k] = ("cik", "CIK %d" % cik)
                continue
            for c_ in cus_noms:
                ok, n_, e_ = accord_13f(d, ref_n1.get(c_, ref13), c_, r.premier, r.dernier)
                if ok:
                    bons[k] = ("cusip13f", "%s (%d trimestres, écart médian %.2f %%)" % (c_, n_, 100 * e_))
                    cus_ok = c_
                    cus_de[k] = c_
                    break
        for k, d in cand.items():                   # (c) recoupement avec une série déjà retenue
            if k in bons:
                continue
            for k2 in list(bons):
                rho, n_ = correlation(d, cand[k2])
                if rho > 0.98:
                    bons[k] = ("recoupement", "%s, corrélation %.3f sur %d séances" % (k2, rho, n_))
                    break
        for k, (regle, det) in bons.items():
            lignes.append((r.symbole, k, regle, det, len(cand[k]), cus_de.get(k, cus_ok)))
        if not bons:
            continue
        ordre = [k for k in ("huge", "wiki", "johnbrick", "dgawlik", "camnugent") if k in bons]
        a = assembler([cand[k][["date", "o", "c", "v"]] for k in ordre])
        # cours nominal : bruts quand ils existent ; sinon clôture ajustée × (cours 13F / clôture) du dernier trimestre
        bl = [cand[k].set_index("date")["brut"] for k in ("wiki", "johnbrick", "dgawlik", "camnugent") if k in bons]
        brut = pd.concat(bl) if bl else pd.Series(dtype=float)
        brut = brut[~brut.index.duplicated()].dropna()
        a = a.set_index("date")
        a["cs"] = brut.reindex(a.index)
        if a["cs"].isna().any():
            cus = cus_ok or (cus_noms[0] if cus_noms else None)
            if cus is not None or len(brut):
                # rapport nominal / ajusté : aux dates de cours bruts, sinon aux fins de trimestre 13F
                rap = (a["cs"] / a["c"]).dropna()
                if cus is not None:
                    q = (ref_n1[cus] if cus in ref_n1 else ref13)[cus].dropna()
                    q = q[(q.index >= a.index.min()) & (q.index <= a.index.max())]
                    cq = a["c"].reindex(q.index, method="ffill", tolerance=pd.Timedelta(days=6))
                    rap = pd.concat([rap, (np.exp(q) / cq).dropna()]).sort_index()
                    rap = rap[~rap.index.duplicated()]
                if len(rap):
                    k_ = rap.reindex(a.index, method="ffill").bfill()
                    a["cs"] = a["cs"].fillna(a["c"] * k_)
        if a["cs"].isna().all():
            lignes.append((r.symbole, "-", "sans_cours_nominal", "capitalisation impossible", 0, None))
            continue
        a["cs"] = a["cs"].ffill().bfill()
        if r.symbole in DISTRIBUTIONS:
            dj, cash = DISTRIBUTIONS[r.symbole]
            dj = pd.Timestamp(dj)
            if dj in a.index and (a.index < dj).any():
                av = a.index[a.index < dj][-1]
                reel = (a.loc[dj, "cs"] + cash) / a.loc[av, "cs"]          # (nouveau cours + espèces) / ancien
                fac = a.loc[dj, "c"] / (a.loc[av, "c"] * reel)
                a.loc[a.index < dj, ["c", "o"]] *= fac      # le cours nominal (cs) ne change pas
        sp = (a["cs"] / a["cs"].shift()) / (a["c"] / a["c"].shift())
        a["split"] = np.where((sp > 1.4) | (sp < 0.7), sp.round(2), 1.0)
        a["split"] = a["split"].fillna(1.0)
        a = a.reset_index()
        a["ticker"] = "K:" + r.symbole
        sorties.append(a[["date", "ticker", "o", "c", "cs", "v", "split"]])
    ctl = pd.DataFrame(lignes, columns=["symbole", "source", "regle", "detail", "jours", "cusip8"])
    ctl.to_csv(chemin("donnees", "derive", "kaggle_valides.csv"), index=False)
    if sorties:
        p = pd.concat(sorties, ignore_index=True)
        p.to_parquet(chemin("donnees", "derive", "prix_kaggle.parquet"), index=False)
        print("séries retenues : %d membres, %d jours-cours" % (p["ticker"].nunique(), len(p)))
    print(ctl.groupby(["source", "regle"]).size().to_string())


if __name__ == "__main__":
    main()
