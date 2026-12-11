"""Positions 13F et arête « actionnaires communs » (T-10, plan/09 §4).

Sources (plan/09 §8.2) :
- 1999 T1 → 2013 T1 : base Backus-Conlon-Sinkinson (13F d'origine analysés, CC0), donnees/brut/bcs_13f ;
- 2013 T2 → aujourd'hui : jeux « Form 13F data sets » de la SEC, donnees/brut/sec_13f.
Chaque position garde sa date de dépôt : elle n'est connue qu'à partir de ce jour.

Aucun filtre n'est appliqué ici : ni nombre de voisins, ni exclusion des gérants indiciels. On garde, pour chaque
paire, la mesure calculée avec tous les gérants ET la part apportée par les gérants indiciels (liste éditable
donnees/brut/sp500/gerants_indiciels.csv). Les filtres sont des paramètres choisis par l'utilisateur
(config.yaml, section actionnaires_communs) et s'appliquent au moment de construire les voisins.

Mesure (Antón & Polk 2014) : FCAP_ij = Σ_f∈F_ij (V_i^f + V_j^f) / (ME_i + ME_j), F_ij = gérants qui détiennent i et j,
V = valeur détenue (actions déclarées × cours brut à la date du portefeuille), ME = capitalisation de l'entreprise.
"""
import glob
import os
import re
import zipfile

import numpy as np
import pandas as pd

from ig import chemin

BCS = ("donnees", "brut", "bcs_13f")
SEC13F = ("donnees", "brut", "sec_13f")
FIN_BCS = 20130331                  # dernier trimestre pris dans BCS ; ensuite, jeux SEC
MOTIF_INDICIELS = r"VANGUARD GROUP|BLACKROCK|BARCLAYS GLOBAL INVESTORS|STATE STREET (CORP|GLOBAL|BANK)"


# abréviations des noms d'émetteurs dans les 13F → une forme commune (« AVALONBAY CMNTYS » = « AVALONBAY COMMUNITIES »)
ABREGES = {"COMMUNITIES": "CMNTYS", "COMMUNICATIONS": "COMMUNICATIONS", "INTERNATIONAL": "INTL", "INTERNATL": "INTL",
           "PROPERTIES": "PPTYS", "RESOURCES": "RES", "SERVICES": "SVCS", "SYSTEMS": "SYS", "FINANCIAL": "FINL",
           "ENTERTAINMENT": "ENTMT", "MANAGEMENT": "MGMT", "CONTROLS": "CTLS", "INDUSTRIES": "INDS",
           "LABORATORIES": "LABS", "MANUFACTURING": "MFG", "NATIONAL": "NATL", "AMERICA": "AMER", "AMERICAN": "AMERN",
           "TECHNOLOGIES": "TECHNOLOGIES", "TECHNOLOGY": "TECHNOLOGY", "PHARMACEUTICALS": "PHARMACEUTICALS",
           "PRODUCTS": "PRODS", "PARTNERS": "PARTNERS", "INVESTMENT": "INVT", "INVESTMENTS": "INVTS", "BANCORPORATION":
           "BANCORPORATION", "ELECTRIC": "ELEC", "SOUTHERN": "SOUTHN", "UNITED": "UTD", "GENERAL": "GEN",
           "SCIENTIFIC": "SCIENTIFIC", "COMPUTER": "COMPUTER", "SOLUTIONS": "SOLUTIONS", "HEALTHCARE": "HEALTHCARE",
           "BRANDS": "BRANDS", "ENERGY": "ENERGY", "REALTY": "RLTY", "TRUST": "TR", "STORES": "STORES",
           "CORPORATE": "CORPORATE"}


def norm_nom(s):
    s = re.sub(r"/[A-Z]{2,3}/?$", " ", str(s).upper().strip())        # suffixe d'État ajouté par la SEC : /PA/, /DE/
    s = re.sub(r"/NEW/?|/OLD/?", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = " ".join(ABREGES.get(w, w) for w in s.split())
    s = re.sub(r"\b(INC|CORP|CORPORATION|CO|COMPANY|LTD|PLC|THE|HLDGS|HOLDINGS|GROUP|N V|NV|SA|LP|DEL|NEW|COM|"
               r"CL A|CL B|CLASS|INCORPORATED|LIMITED)\b", " ", s)
    return " ".join(s.split())


def _ouvrir(z, nom):
    """Fichier d'une archive SEC, à la racine ou dans un sous-dossier (archive 2025 T3)."""
    for n in z.namelist():
        if n == nom or n.endswith("/" + nom):
            return z.open(n)
    raise KeyError(nom)


def _zips_sec():
    return sorted(glob.glob(chemin(*SEC13F, "*_form13f.zip")))


def _soumissions(z):
    s = pd.read_csv(_ouvrir(z, "SUBMISSION.tsv"), sep="\t", dtype=str)
    c = pd.read_csv(_ouvrir(z, "COVERPAGE.tsv"), sep="\t", dtype=str,
                    usecols=["ACCESSION_NUMBER", "ISAMENDMENT", "AMENDMENTTYPE", "FILINGMANAGER_NAME"])
    s = s.merge(c, on="ACCESSION_NUMBER", how="left")
    s = s[s["SUBMISSIONTYPE"].isin(["13F-HR", "13F-HR/A"])]
    # amendements : seules les « nouvelles positions » s'ajoutent ; les « restatements » sont ignorés (on garde la
    # version connue au premier dépôt, point-in-time)
    amd = s["SUBMISSIONTYPE"].eq("13F-HR/A")
    s = s[~amd | s["AMENDMENTTYPE"].str.upper().str.contains("NEW HOLDINGS", na=False)]
    s["fdate"] = pd.to_datetime(s["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    s["rdate"] = pd.to_datetime(s["PERIODOFREPORT"], format="%d-%b-%Y", errors="coerce")
    return s.dropna(subset=["fdate", "rdate"])


def noms_emetteurs():
    """(cusip8, nom normalisé, nb de lignes) sur tous les jeux SEC — actions ordinaires seulement."""
    out = []
    for f in _zips_sec():
        z = zipfile.ZipFile(f)
        d = pd.read_csv(_ouvrir(z, "INFOTABLE.tsv"), sep="\t", dtype=str,
                        usecols=["NAMEOFISSUER", "CUSIP", "TITLEOFCLASS", "PUTCALL"], on_bad_lines="skip")
        d = d[d["PUTCALL"].isna() & d["TITLEOFCLASS"].str.upper().str.contains(r"COM|CL |CLASS|SHS|ORD", na=False)]
        d["cusip8"] = d["CUSIP"].str.upper().str[:8]
        out.append(d.groupby(["cusip8", "NAMEOFISSUER"]).size().rename("n").reset_index())
    n = pd.concat(out).groupby(["cusip8", "NAMEOFISSUER"])["n"].sum().reset_index()
    n["cle"] = n["NAMEOFISSUER"].map(norm_nom)
    return n


import re as _re_fonds


def table_cusip(tickers, noms, actuels=None):
    """cusip8 → ticker du panneau. Deux routes : PERMNO (BCS out_scrape, CUSIP CRSP) puis nom d'émetteur (jeux SEC).
    Un CUSIP réclamé par deux entités est écarté et signalé. Retourne (table, conflits)."""
    o = pd.read_parquet(chemin(*BCS, "out_scrape.parquet"), columns=["ncusip", "permno"]).drop_duplicates()
    pm = pd.read_csv(chemin("donnees", "derive", "permno_ticker.csv")).dropna(subset=["permno"])
    pm = pm[pm["statut"].isin(["ok", "ok_volume", "ok_classe", "ok_prix"])]
    # clé suffixée (« T:PX-201810 ») et clé de base (« T:PX ») du même titre : le panneau n'utilise que la base ; sans
    # cela, le CUSIP est « réclamé deux fois » et écarté pour les deux (audit v5 N3 : Praxair, Aetna sans 13F)
    import re as _re
    base_ = pm["ticker"].map(lambda x: _re.sub(r"-\d{6}$", "", x))
    pm = pm[~((base_ != pm["ticker"]) & base_.isin(set(pm["ticker"])))]
    # séries FNSPID validées par CRSP (« F:<symbole> ») : leur PERMNO vient de scripts/fnspid_valides.py
    fv = chemin("donnees", "derive", "fnspid_valides.csv")
    if os.path.exists(fv):
        f_ = pd.read_csv(fv)
        f_ = f_[f_["statut"] == "valide"].dropna(subset=["permno"])
        pm = pd.concat([pm, pd.DataFrame({"ticker": "F:" + f_["symbole"], "permno": f_["permno"],
                                          "statut": "ok"})], ignore_index=True)
    pm = pm[pm["ticker"].isin(tickers)]
    pm["permno"] = pm["permno"].astype(int)
    a = o.merge(pm, on="permno")[["ncusip", "ticker"]].rename(columns={"ncusip": "cusip8"})
    a["source"] = "permno"
    # 29/11/2026 : CUSIP établis lors de la validation des cours (13F + nom de l'émetteur) : FNSPID « F: » sans PERMNO
    # (Frontier, WestRock) et Kaggle « K: » (scripts/cours_kaggle.py) ; route sûre, prioritaire comme le PERMNO
    v_ = []
    if os.path.exists(fv):
        f_ = pd.read_csv(fv)
        if "cusip8" in f_:
            f_ = f_[(f_["statut"] == "valide") & f_["cusip8"].notna()]
            v_.append(pd.DataFrame({"cusip8": f_["cusip8"], "ticker": "F:" + f_["symbole"]}))
    kv = chemin("donnees", "derive", "kaggle_valides.csv")
    if os.path.exists(kv):
        k_ = pd.read_csv(kv)
        if "cusip8" in k_:
            k_ = k_[k_["cusip8"].notna()].drop_duplicates("symbole")
            v_.append(pd.DataFrame({"cusip8": k_["cusip8"], "ticker": "K:" + k_["symbole"]}))
    if v_:
        v_ = pd.concat(v_)
        v_ = v_[v_["ticker"].isin(tickers)].assign(source="permno")
        a = pd.concat([a, v_], ignore_index=True)
    em = noms_emetteurs()
    cle = {}
    for t in tickers:
        n = noms.get(t, "")
        k = norm_nom(n)
        if k and n != t:                       # nom connu (noms_societes renvoie le ticker quand il n'en a pas)
            cle.setdefault(k, []).append(t)
    # garde-fous du rapprochement par le nom (audit du 09/12/2026) : des gérants déclarent des ETF Franklin et Fiserv sous
    # « Franklin Resources » (10 CUSIP rattachés à BEN : défauts de livraison et positions 13F contaminés). Un CUSIP est
    # refusé si son nom PRINCIPAL (le plus déclaré) est celui d'un fonds, ou est le nom d'une AUTRE société de l'univers,
    # ou si son nom principal diffère ET que son émetteur n'est pas celui des CUSIP sûrs de la société. Une égalité stricte des
    # noms écartait de vrais CUSIP renommés (BXP, Dayforce, GE Aerospace, Wabtec…)
    # tri STABLE et départage par le nom : sans lui, 502 352 égalités (n = 1) rendaient le nom principal, donc le verdict,
    # variable d'une exécution à l'autre (relecteur-code, 09/12/2026)
    principal = (em.sort_values(["n", "NAMEOFISSUER"], ascending=[False, True], kind="stable")
                 .drop_duplicates("cusip8").set_index("cusip8"))
    fonds = _re_fonds.compile(r"\bETF\b|\bFUND\b|\bFD\b|\bFDS\b|\bTR\b.*\bETF|PORTFOLIO|MUNICIPAL|SENIOR LOAN|"
                              r"\bETN\b|\bINDEX\b|\bFTSE\b|INVESTMENT GRADE|INVT GRADE|\bINCM FD", _re_fonds.I)
    em = em[em["cle"].isin(cle)]

    emetteurs_surs = a.assign(e=a["cusip8"].astype(str).str[:6]).groupby("ticker")["e"].agg(set).to_dict()

    GENERIQUES = {"AMERICAN", "FIRST", "UNITED", "NATIONAL", "GENERAL", "INTERNATIONAL", "GLOBAL", "PACIFIC", "WESTERN",
                  "SOUTHERN", "NORTHERN", "EASTERN", "CENTRAL", "CAPITAL", "FINANCIAL", "ENERGY", "HEALTH", "SECURITY"}

    def _meme_nom(x, y):
        # noms tronqués dans les 13F (« COCA-COLA EUROPACIFIC PARTNE ») ou abrégés (« US BANCORP DEL », « TRAVEL PLUS
        # LEISURE ») : l'un est préfixe de l'autre, mots « PLUS » et « AND » ignorés
        x_ = [m for m in x.split() if m not in ("PLUS", "AND")]
        y_ = [m for m in y.split() if m not in ("PLUS", "AND")]
        n_ = min(len(x_), len(y_))
        # mots identiques jusqu'au plus court des deux noms ; un nom d'UN seul mot court (« FIRST », « AMERICAN ») n'est
        # accepté comme préfixe que si les deux noms sont identiques
        if n_ and x_[:n_] == y_[:n_] and (n_ >= 2 or len(x_) == len(y_) or len(x_[0]) >= 5 and x_[0] not in GENERIQUES):
            return True
        x_, y_ = " ".join(x_), " ".join(y_)                 # mot tronqué en fin de nom (« PARTNE »)
        court, long_ = sorted((x_, y_), key=len)
        return len(court) >= 5 and long_.startswith(court)

    def _accepte(cu, k, tk):
        if cu not in principal.index:
            return True
        nom_p, cle_p = str(principal.at[cu, "NAMEOFISSUER"]), principal.at[cu, "cle"]
        if fonds.search(nom_p) and not fonds.search(str(noms.get(tk, ""))):   # sauf fonds fermés de l'univers (ACV, FMY)
            return False
        if cle_p != k and cle_p in cle:
            return False
        # émetteur (6 premiers caractères) : si la société a des CUSIP sûrs (route PERMNO), le CUSIP trouvé par le nom doit
        # avoir le même émetteur ; un renommage le garde (GE Aerospace 369604, Wabtec 929740), un symbole repris par une
        # autre société non (BBT : Berkshire Hills/Beacon ; CCU : Cervecerías Unidas, pas Clear Channel)
        # … mais seulement quand le nom principal DIFFÈRE de celui de la société : une réorganisation en holding garde le nom
        # et change d'émetteur (APA, Booking, Aon, Trane…)
        surs = emetteurs_surs.get(tk)
        return _meme_nom(cle_p, k) or not surs or cu[:6] in surs
    lignes = []
    for k, g in em.groupby("cle"):
        ts = cle[k]
        if len(ts) != 1 and actuels:         # même société renommée (LB → BBWI, BBT → TFC) : le symbole coté aujourd'hui
            ts = [x for x in ts if x in actuels] or ts
        if len(ts) != 1:                     # plusieurs classes ou homonymes : on ne tranche pas par le nom
            continue
        tot = g["n"].sum()
        for cu, n in zip(g["cusip8"], g["n"]):
            if n >= 0.05 * tot and _accepte(cu, k, ts[0]):   # déclaré sous ce nom (pas une faute isolée), pas un fonds
                lignes.append((cu, ts[0], "nom"))
    b = pd.DataFrame(lignes, columns=["cusip8", "ticker", "source"])
    t = pd.concat([a, b]).drop_duplicates(["cusip8", "ticker"])
    multi = t.groupby("cusip8")["ticker"].nunique()
    amb = t[t["cusip8"].isin(multi[multi > 1].index)]
    # conflit : on garde la route PERMNO si elle existe, sinon on écarte
    garde = amb[amb["source"].eq("permno")]
    ok = pd.concat([t[~t["cusip8"].isin(amb["cusip8"])], garde.drop_duplicates("cusip8", keep=False)])
    return ok.reset_index(drop=True), amb.sort_values("cusip8")


def gerants_indiciels():
    """Liste éditable des gérants indiciels ; créée par motif de nom si absente."""
    p = chemin("donnees", "brut", "sp500", "gerants_indiciels.csv")
    if os.path.exists(p):
        return set(pd.read_csv(p).query("garder == 1")["cik"].astype(int))
    c = pd.read_csv(chemin(*BCS, "cikmap.tab"), sep=None, engine="python")
    c = c[["cik", "cikname"]].rename(columns={"cikname": "nom"})
    for f in _zips_sec():
        s = _soumissions(zipfile.ZipFile(f))
        c = pd.concat([c, pd.DataFrame({"cik": s["CIK"].astype(int), "nom": s["FILINGMANAGER_NAME"]})])
    c = c.dropna().drop_duplicates()
    c = c[c["nom"].str.upper().str.contains(MOTIF_INDICIELS) & ~c["nom"].str.upper().str.contains("RESEARCH")]
    c = c.groupby("cik")["nom"].agg(lambda x: " | ".join(sorted(set(x)))[:200]).reset_index()
    c["garder"] = 1
    c.to_csv(p, index=False)
    return set(c["cik"].astype(int))


def positions(table):
    """Positions (gerant, ticker, cusip8, rdate, fdate, actions) des titres de `table`, BCS puis SEC."""
    c2t = dict(zip(table["cusip8"], table["ticker"]))
    s = pd.read_parquet(chemin(*BCS, "scrape_parsed.parquet"))
    s = s[(s["rdate"] <= FIN_BCS) & s["filetype"].isin(["13F-HR", "13F-HR/A"])]
    s["ticker"] = s["cusip"].str.upper().map(c2t)
    s = s.dropna(subset=["ticker"])
    bcs = pd.DataFrame({"gerant": s["cik"].astype(np.int64), "ticker": s["ticker"], "cusip8": s["cusip"].str.upper(),
                        "rdate": pd.to_datetime(s["rdate"].astype(str)), "fdate": pd.to_datetime(s["fdate"].astype(str)),
                        "actions": s["shares"].astype(float)})
    out = [bcs]
    for f in _zips_sec():
        z = zipfile.ZipFile(f)
        sub = _soumissions(z)
        sub = sub[sub["rdate"] > pd.Timestamp(str(FIN_BCS))]
        d = pd.read_csv(_ouvrir(z, "INFOTABLE.tsv"), sep="\t", dtype={"CUSIP": str, "ACCESSION_NUMBER": str},
                        usecols=["ACCESSION_NUMBER", "CUSIP", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"],
                        on_bad_lines="skip")
        d = d[d["PUTCALL"].isna() & d["SSHPRNAMTTYPE"].eq("SH")]
        d["ticker"] = d["CUSIP"].str.upper().str[:8].map(c2t)
        d = d.dropna(subset=["ticker"]).merge(sub[["ACCESSION_NUMBER", "CIK", "rdate", "fdate"]], on="ACCESSION_NUMBER")
        out.append(pd.DataFrame({"gerant": d["CIK"].astype(np.int64), "ticker": d["ticker"],
                                 "cusip8": d["CUSIP"].str.upper().str[:8], "rdate": d["rdate"],
                                 "fdate": d["fdate"], "actions": pd.to_numeric(d["SSHPRNAMT"], errors="coerce")}))
    p = pd.concat(out, ignore_index=True).dropna()
    p = p[p["actions"] > 0]
    # plusieurs lignes par gérant (sous-gérants, classes de discrétion) : somme ; le dépôt d'origine date la position
    return (p.groupby(["gerant", "ticker", "cusip8", "rdate"], as_index=False)
             .agg(fdate=("fdate", "min"), actions=("actions", "sum")))


def valeurs(pos, prix_brut, cap_firme):
    """Valeur de chaque position 13F (actions × cours), avec deux garde-fous (14/11/2026) :
    1. une AUTRE classe d'actions n'est valorisée à son propre cours 13F (cours_cusip) que si la valeur totale déclarée
       sur cette classe reste sous la capitalisation de l'entreprise : sinon, des actions mal déclarées sous le CUSIP
       d'une classe chère explosent la valeur (1,55 M d'actions « Berkshire A » à ~500 000 $, alors qu'il en existe
       ~0,6 M : en réalité des actions B) ; on garde alors le cours de la classe principale ;
    2. la valeur totale détenue dans une entreprise est ramenée à sa capitalisation au plus (convention de Nagel 2005 ;
       double comptage des ventes à découvert), pour que les parts détenues et la mesure FCAP restent ≤ 100 %."""
    i = pos["i"].values
    val = pos["actions"].values * prix_brut[i]
    if "cours_cusip" in pos and "cusip8" in pos:
        cc = pos["cours_cusip"].values
        alt = pos["actions"].values * cc
        a_cc = np.isfinite(alt)
        if a_cc.any():
            cle = pd.Series(i[a_cc]).astype(str) + "|" + pd.Series(pos["cusip8"].values[a_cc]).astype(str)
            tot = pd.Series(alt[a_cc]).groupby(cle.values).transform("sum").values
            ok = tot <= np.nan_to_num(cap_firme[i[a_cc]], nan=np.inf)
            v_ = val[a_cc]
            v_[ok] = alt[a_cc][ok]
            val[a_cc] = v_
    val = np.where(np.isfinite(val) & (val > 0), val, 0.0)
    tot_i = np.bincount(i, weights=val, minlength=len(cap_firme))
    with np.errstate(all="ignore"):
        echelle = np.where(np.isfinite(cap_firme) & (tot_i > cap_firme), cap_firme / tot_i, 1.0)
    return val * echelle[i]


def fcap_trimestre(pos, idx, prix_brut, cap_firme, indiciels):
    """Paires d'un trimestre. pos : positions (gerant, i, actions) ; prix_brut, cap_firme : [N] à la date du
    portefeuille. Retourne (i, j, fcap_tous, fcap_indiciels, n_gerants_communs), i < j."""
    from scipy import sparse
    pos = pos[np.isfinite(prix_brut[pos["i"].values]) & np.isfinite(cap_firme[pos["i"].values])]
    g, gi = np.unique(pos["gerant"].values, return_inverse=True)
    N = len(cap_firme)
    val = valeurs(pos, prix_brut, cap_firme)       # autre classe et plafond au capital : voir valeurs()
    # aucune coupure automatique : les positions aberrantes sont diagnostiquées une par une
    # (scripts/diagnostic_13f.py) et corrigées par cause dans donnees/brut/sp500/corrections_13f.csv
    ok = val > 0
    A = sparse.csr_matrix((val[ok], (gi[ok], pos["i"].values[ok])), shape=(len(g), N))
    C = (A > 0).astype(np.float64)
    me = np.where(np.isfinite(cap_firme), cap_firme, np.inf)

    def mesure(A, C):
        num = (A.T @ C) + (C.T @ A)          # Σ_f (V_i^f + V_j^f) sur les gérants communs
        num = sparse.triu(num, k=1).tocoo()
        return num
    tous = mesure(A, C)
    est_ind = np.isin(g, list(indiciels)).astype(np.float64)
    D = sparse.diags(est_ind)
    ind = mesure(D @ A, D @ C).toarray()          # N ≤ ~900 : matrices denses sans difficulté
    nb = (C.T @ C).toarray()
    i, j = tous.row, tous.col
    den = me[i] + me[j]
    return pd.DataFrame({"i": i.astype(np.int32), "j": j.astype(np.int32),
                         "fcap_tous": (tous.data / den).astype(np.float32),
                         "fcap_indiciels": (ind[i, j] / den).astype(np.float32),
                         "n_communs": nb[i, j].astype(np.int32)})


def voisins(paires, dispo, N, k, avec_indiciels):
    """Filtres de l'utilisateur appliqués à un mois : paires (i, j, fcap_tous, fcap_indiciels) → [N,k] voisins et poids.
    k : nombre de voisins gardés par entreprise (choisi par l'utilisateur) ; avec_indiciels : True = mesure avec
    tous les gérants, False = sans Vanguard / BlackRock / State Street."""
    from ig.donnees.aretes import topk
    w = paires["fcap_tous"].values - (0 if avec_indiciels else paires["fcap_indiciels"].values)
    sim = np.full((N, N), np.nan, np.float32)
    sim[paires["i"].values, paires["j"].values] = w
    sim[paires["j"].values, paires["i"].values] = w
    sim[sim <= 0] = np.nan
    return topk(sim, dispo, k)


def candidats(pa, m, idx, k_max=20):
    """Paires du dernier trimestre connu au mois m (chaîne AAAA-MM), SANS filtre de l'utilisateur : pour l'affichage
    et l'export, on garde les k_max plus fortes de chaque entreprise selon chacune des deux mesures (avec / sans
    gérants indiciels), pour que le filtre (k ≤ k_max, avec ou sans) puisse être choisi après coup."""
    if pa is None:
        return pd.DataFrame(columns=["i", "j", "fcap_tous", "fcap_hors_indiciels", "n_communs"])
    d = pa[pa["mois_dispo"] <= str(m)]
    if d.empty:
        return pd.DataFrame(columns=["i", "j", "fcap_tous", "fcap_hors_indiciels", "n_communs"])
    d = d[d["mois_dispo"] == d["mois_dispo"].max()]
    ok = set(int(i) for i in idx)
    d = d[d["i"].isin(ok) & d["j"].isin(ok)].copy()
    d["fcap_hors_indiciels"] = d["fcap_tous"] - d["fcap_indiciels"]
    garde = set()
    for col in ("fcap_tous", "fcap_hors_indiciels"):
        for c in ("i", "j"):
            garde |= set(d.sort_values(col, ascending=False).groupby(c).head(k_max).index)
    return d.loc[sorted(garde), ["i", "j", "fcap_tous", "fcap_hors_indiciels", "n_communs"]]
