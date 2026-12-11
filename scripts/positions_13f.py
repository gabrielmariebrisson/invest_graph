"""Construit la table CUSIP → entité, la liste des gérants indiciels et les positions 13F datées (sans filtre).

Sorties :
  donnees/derive/cusip_entites.csv          (cusip8, ticker, source)
  donnees/derive/cusip_conflits.csv         (CUSIP réclamés par plusieurs entités : à relire)
  donnees/brut/sp500/gerants_indiciels.csv  (liste éditable : garder = 0 pour retirer un gérant)
  donnees/derive/positions_13f.parquet      (gerant, ticker, rdate, fdate, actions)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from ig.donnees import treize_f  # noqa: E402
from exporter_explorateur import actuels_verifies, noms_societes  # noqa: E402


def valider_par_cours(p):
    """Garde un couple (CUSIP, trimestre) seulement si son cours 13F (donnees/derive/cours_13f.parquet, produit par
    scripts/controle_cours_13f.py) correspond à notre cours brut du titre à 20 % près : écarte les CUSIP d'une autre
    société (ancien Broadcom Corp sous AVGO) ou périmés après une fusion. Titres Tiingo (T:) : non contrôlés."""
    import numpy as np
    import pandas as pd
    from diagnostic_13f import cours_bruts
    cp = chemin("donnees", "derive", "cours_13f.parquet")
    if not os.path.exists(cp):
        print("cours_13f.parquet absent : positions non contrôlées", flush=True)
        return p
    c = pd.read_parquet(cp)
    cles = p[["ticker", "cusip8", "rdate"]].drop_duplicates().merge(c, on=["cusip8", "rdate"], how="left")
    yahoo = [x for x in cles["ticker"].unique() if not x.startswith("T:")]
    cb = cours_bruts(yahoo, sorted(cles["rdate"].unique()))
    cles["cours_nous"] = [cb.get((x, d), np.nan) for x, d in zip(cles["ticker"], cles["rdate"])]
    cles["ratio"] = cles["cours_nous"] / cles["cours_13f"]
    rej = cles[np.isfinite(cles["ratio"]) & (np.abs(np.log(cles["ratio"])) > np.log(1.2))].copy()
    # émetteur = 6 premiers caractères du CUSIP. Un CUSIP du même émetteur qu'un CUSIP validé du titre est une AUTRE
    # CLASSE d'actions de la même société (Berkshire A sous BRK-B, Lennar B sous LEN) : vrais actionnaires, gardés et
    # valorisés à leur propre cours 13F. Sinon : autre société ou ancien CUSIP périmé → écarté.
    # émetteur de référence = celui du CUSIP le plus détenu (nombre de gérants) pour ce titre CE trimestre-là, s'il a
    # passé le contrôle de cours ; une coïncidence de cours (ETF Franklin ≈ 25 $ ≈ BEN) ne suffit plus
    nb = p.groupby(["ticker", "cusip8", "rdate"]).size().rename("detenteurs").reset_index()
    ok = cles[np.isfinite(cles["ratio"]) & (np.abs(np.log(cles["ratio"])) <= np.log(1.2))]
    nb = nb.merge(ok[["ticker", "cusip8", "rdate"]], on=["ticker", "cusip8", "rdate"])
    princ = nb.sort_values("detenteurs", ascending=False).drop_duplicates(["ticker", "rdate"])
    em_ref = {(t, r): c_[:6] for t, r, c_ in zip(princ["ticker"], princ["rdate"], princ["cusip8"])}
    # … et détenu par au moins 5 gérants ce trimestre : un ancien CUSIP du même émetteur, caduc après un regroupement
    # d'actions (ancien Motorola sous MSI, ancien Tenet sous THC), n'est plus déclaré que par 1 ou 2 gérants
    det_tous = p.groupby(["ticker", "cusip8", "rdate"]).size().to_dict()
    rej["autre_classe"] = [em_ref.get((t, r)) == c_[:6] and det_tous.get((t, c_, r), 0) >= 5
                           for t, r, c_ in zip(rej["ticker"], rej["rdate"], rej["cusip8"])]
    rej["cause"] = np.where(rej["autre_classe"], "autre classe de la même société : gardée, valorisée à son propre cours",
                            "autre société ou ancien CUSIP périmé : écartée")
    rej.to_csv(chemin("resultats", "verification", "positions_rejetees.csv"), index=False)
    classes = rej[rej["autre_classe"]]
    prix_classe = {(t, c_, r): px for t, c_, r, px in zip(classes["ticker"], classes["cusip8"], classes["rdate"],
                                                         classes["cours_13f"])}
    ecart = rej[~rej["autre_classe"]]
    cle = set(zip(ecart["ticker"], ecart["cusip8"], ecart["rdate"]))
    garde = [(t, c_, r) not in cle for t, c_, r in zip(p["ticker"], p["cusip8"], p["rdate"])]
    p = p[garde].copy()
    p["cours_cusip"] = [prix_classe.get((t, c_, r), np.nan) for t, c_, r in zip(p["ticker"], p["cusip8"], p["rdate"])]
    print("contrôle par le cours : %d couples (titre, CUSIP, trimestre) hors cours ; %d autres classes gardées, "
          "%d écartés (%d positions retirées)" % (len(rej), len(classes), len(ecart), len(garde) - sum(garde)), flush=True)
    print("écartés :", ecart.groupby("ticker").size().sort_values(ascending=False).head(12).to_dict(), flush=True)
    print("autres classes :", classes.groupby("ticker").size().sort_values(ascending=False).head(12).to_dict(), flush=True)
    return p


def corriger_depots(p):
    """Dépôts entiers mal saisis (une ligne par cause dans resultats/verification/depots_13f_corriges.csv).
    Un dépôt (gérant, trimestre) est suspect si ≥ 80 % de ses positions sautent d'un facteur > 5 par rapport aux DEUX
    trimestres voisins, dans le même sens, alors que ces voisins sont cohérents entre eux (≤ ×2). Deux modèles :
      unité     : actions déclarées × constante (milliers, centaines…) → divisées par cette constante ;
      valeur    : valeur en $ (ou en milliers de $) saisie à la place du nombre d'actions → divisée par le cours.
    On garde le modèle le moins dispersé ; si aucun ne s'ajuste (écart-type du log > 0,35), le dépôt est écarté."""
    import numpy as np
    import pandas as pd
    from diagnostic_13f import cours_bruts
    q = p.groupby(["gerant", "ticker", "rdate"], as_index=False)["actions"].sum()
    q = q.sort_values(["gerant", "ticker", "rdate"])
    g = q.groupby(["gerant", "ticker"])["actions"]
    q["av"], q["ap"] = g.shift(1), g.shift(-1)
    # deux voisins cohérents entre eux : saut > ×5 dans le même sens ; un seul voisin (premier ou dernier trimestre
    # du gérant sur ce titre) : saut > ×20, plus exigeant faute de recoupement
    deux = q["av"].notna() & q["ap"].notna()
    x2 = q[deux & (np.abs(np.log(q["av"] / q["ap"])) < np.log(2))].copy()
    x2["lr"] = np.log(x2["actions"] / np.sqrt(x2["av"] * x2["ap"]))
    x2["pic"] = (np.abs(np.log(x2["actions"] / x2["av"])) > np.log(5)) & (np.abs(np.log(x2["actions"] / x2["ap"])) > np.log(5)) \
        & (np.sign(np.log(x2["actions"] / x2["av"])) == np.sign(np.log(x2["actions"] / x2["ap"])))
    x1 = q[~deux & (q["av"].notna() | q["ap"].notna())].copy()
    x1["lr"] = np.log(x1["actions"] / x1["av"].fillna(x1["ap"]))
    x1["pic"] = np.abs(x1["lr"]) > np.log(20)
    x = pd.concat([x2, x1], ignore_index=True)
    f = x.groupby(["gerant", "rdate"]).agg(n=("pic", "size"), part=("pic", "mean")).reset_index()
    sus = f[(f["n"] >= 10) & (f["part"] >= 0.8)]
    if sus.empty:
        return p
    x = x.merge(sus[["gerant", "rdate"]], on=["gerant", "rdate"])
    yahoo = [t for t in x["ticker"].unique() if not t.startswith("T:")]
    cb = cours_bruts(yahoo, sorted(x["rdate"].unique()))
    x["px"] = [cb.get((t, d), np.nan) for t, d in zip(x["ticker"], x["rdate"])]
    lignes, regle = [], {}
    for (ge, rd), h in x.groupby(["gerant", "rdate"]):
        c_unite = float(np.median(h["lr"]))
        d_unite = float(np.std(h["lr"] - c_unite))
        hp = h[np.isfinite(h["px"])]
        lv = np.log(hp["px"]) if len(hp) else pd.Series(dtype=float)
        c_val = float(np.median(hp["lr"] - lv)) if len(hp) >= 5 else np.nan
        d_val = float(np.std(hp["lr"] - lv - c_val)) if len(hp) >= 5 else np.inf
        if min(d_unite, d_val) > 0.35:
            modele, action = "aucun", "écarté"
        elif d_unite <= d_val:
            modele, action = "unité", "actions / %.4g" % np.exp(c_unite)
        else:
            modele, action = "valeur", "actions / (cours × %.4g)" % np.exp(c_val)
        regle[(ge, rd)] = (modele, c_unite, c_val)
        lignes.append({"gerant": ge, "rdate": rd, "positions": len(h), "modele": modele, "facteur_unite": np.exp(c_unite),
                       "dispersion_unite": d_unite, "facteur_valeur": np.exp(c_val) if np.isfinite(c_val) else np.nan,
                       "dispersion_valeur": d_val, "correction": action})
    pd.DataFrame(lignes).to_csv(chemin("resultats", "verification", "depots_13f_corriges.csv"), index=False)
    cle = list(zip(p["gerant"], p["rdate"]))
    p = p.copy()
    garde = np.ones(len(p), bool)
    yahoo_p = [t for t in p["ticker"].unique() if not t.startswith("T:")]
    touches = [k for k in set(cle) if k in regle]
    cb2 = cours_bruts(yahoo_p, sorted({rd for _, rd in touches}))
    act = p["actions"].values.astype(float)
    for n_, (k, t) in enumerate(zip(cle, p["ticker"].values)):
        r_ = regle.get(k)
        if r_ is None:
            continue
        modele, c_u, c_v = r_
        if modele == "unité":
            act[n_] = act[n_] / np.exp(c_u)
        elif modele == "valeur":
            px = cb2.get((t, k[1]))
            if px:
                act[n_] = act[n_] / (px * np.exp(c_v))
            else:
                garde[n_] = False
        else:
            garde[n_] = False
    p["actions"] = act
    d = pd.DataFrame(lignes)
    print("dépôts mal saisis : %d (unité %d, valeur %d, écartés %d) ; %d positions retirées" % (
        len(d), (d["modele"] == "unité").sum(), (d["modele"] == "valeur").sum(), (d["modele"] == "aucun").sum(),
        (~garde).sum()), flush=True)
    return p[garde]


def positions_impossibles(p):
    """Une position supérieure à 100 % du capital de l'entreprise est impossible par définition : erreur de saisie
    sur la ligne (Phocas : 11 fois le capital de Duke Energy). Écartée, cause notée. Capitalisation : panneau."""
    import numpy as np
    import pandas as pd
    from diagnostic_13f import cours_bruts
    pn = chemin("donnees", "derive", "panneau.npz")
    if not os.path.exists(pn):
        return p
    z = np.load(pn)
    m = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
    a_de = {x: i for i, x in enumerate(m["mois"])}
    t_de = {x: i for i, x in enumerate(m["tickers"])}
    a = p["rdate"].dt.strftime("%Y-%m").map(a_de)
    i = p["ticker"].map(t_de)
    ok = a.notna() & i.notna()
    cap = np.full(len(p), np.nan)
    cap[ok.values] = z["cap_firme"][a[ok].astype(int).values, i[ok].astype(int).values]
    yahoo = [t for t in p["ticker"].unique() if not t.startswith("T:")]
    cb = cours_bruts(yahoo, sorted(p["rdate"].unique()))
    px = np.array([cb.get((t, d), np.nan) for t, d in zip(p["ticker"], p["rdate"])])
    if "cours_cusip" in p:
        px = np.where(np.isfinite(p["cours_cusip"].values), p["cours_cusip"].values, px)
    part = p["actions"].values * px / cap
    bad = np.isfinite(part) & (part > 1.0)
    causes = np.where(bad, "position > 100 % du capital : erreur de saisie de la ligne", "")
    # dépôt qui recopie le nombre d'actions en circulation au lieu de ses positions (Metatron Capital, CIK 1718013,
    # décembre 2021 : 99,8 à 100 % de MSFT, UNH, HD, BLK…) : ≥ 10 positions et position médiane > 50 % du capital
    q = pd.DataFrame({"g": p["gerant"].values, "r": p["rdate"].values, "part": part})
    med = q.groupby(["g", "r"])["part"].agg(["median", "size"])
    recop = set(med[(med["size"] >= 10) & (med["median"] > 0.5)].index)
    rec = np.array([(g_, r_) in recop for g_, r_ in zip(q["g"], q["r"])])
    causes = np.where(rec & ~bad, "dépôt recopiant le nombre d'actions en circulation (position médiane > 50 % du capital)", causes)
    bad = bad | rec
    r = p[bad].assign(part=part[bad], cause=causes[bad])
    r.to_csv(chemin("resultats", "verification", "positions_impossibles.csv"), index=False)
    print("positions impossibles écartées : %d (%d gérants) ; dépôts recopiant le nombre d'actions : %d" % (
        bad.sum(), r["gerant"].nunique(), len(recop)), flush=True)
    return p[~bad]


def main():
    t = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))["tickers"]
    table, conflits = treize_f.table_cusip(t, noms_societes(t), actuels_verifies(t))
    table.to_csv(chemin("donnees", "derive", "cusip_entites.csv"), index=False)
    conflits.to_csv(chemin("donnees", "derive", "cusip_conflits.csv"), index=False)
    print("CUSIP : %d titres, %d entités sur %d ; %d CUSIP en conflit" % (
        len(table), table["ticker"].nunique(), len(t), conflits["cusip8"].nunique()), flush=True)
    ind = treize_f.gerants_indiciels()
    print("gérants indiciels :", len(ind), flush=True)
    p = treize_f.positions(table)
    p = valider_par_cours(p)
    p = corriger_depots(p)
    p = positions_impossibles(p)
    p.to_parquet(chemin("donnees", "derive", "positions_13f.parquet"), index=False)
    g = p.groupby("rdate").agg(gerants=("gerant", "nunique"), titres=("ticker", "nunique"), lignes=("actions", "size"))
    print(g.iloc[::4].to_string())
    print("positions :", len(p))


if __name__ == "__main__":
    main()
