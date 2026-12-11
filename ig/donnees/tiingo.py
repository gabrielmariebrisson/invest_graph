"""Cours Tiingo des anciens membres du S&P 500 absents de Yahoo, validés puis mis au format des cours Yahoo.

Validation (même règle que donnees/derive/controle_tiingo_13f.csv) :
- la série doit couvrir au moins 90 % des jours de bourse de la présence du symbole dans l'indice ;
- symbole suffixé « X-AAAAMM » (ticker abandonné en AAAAMM, souvent repris ensuite par une autre société) : la
  série est COUPÉE à la fin du mois AAAAMM, Tiingo ayant pu recoller la série de la société suivante.
Format de sortie (comme ig/donnees/prix) : date, ticker (= « T:<symbole> »), o, c, cs, v, split
  o = ouverture ajustée (adjOpen), c = clôture ajustée (adjClose), cs = clôture ajustée des seuls splits
  (close / produit des splits postérieurs), split = facteur du jour.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from ig import chemin
from ig.donnees.univers import SUFFIXE, base_symbole


def _format(d, cle):
    d = d.sort_values("date").reset_index(drop=True)
    spl = d["splitFactor"].replace(0, 1.0).fillna(1.0).values.astype(float)
    apres = np.r_[np.cumprod(spl[::-1])[::-1][1:], 1.0]          # produit des splits strictement postérieurs
    return pd.DataFrame({"date": pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize(), "ticker": cle,
                         "o": d["adjOpen"].values, "c": d["adjClose"].values, "cs": d["close"].values / apres,
                         "v": d["volume"].values, "split": spl})


def charger_valides(u, seuil=0.9):
    """u : univers_symboles. Renvoie (prix au format Yahoo, {symbole: clé}, contrôle)."""
    m = u[u["mode"] == "sans_cours"].copy()
    m["base"] = m["symbole"].map(base_symbole).str.replace(".", "-").str.upper()
    fichiers = {os.path.basename(f)[:-8].upper(): f for f in glob.glob(chemin("donnees", "brut", "prix_tiingo", "*.parquet"))}
    sorties, sym2cle, ctl = [], {}, []
    # un fichier Tiingo porte l'historique de la DERNIÈRE société à utiliser le symbole : un homonyme plus ancien
    # (autre CIK) recevrait ses cours (Allergan Inc ← Actavis, Nicor ← AGL Resources, Time Warner 1999 ← AOL)
    sp = chemin("donnees", "derive", "sorties_index.csv")
    cik_s = dict(zip(*pd.read_csv(sp)[["symbole", "cik"]].values.T)) if os.path.exists(sp) else {}
    cik_s.update({k: v for k, v in zip(u["symbole"], u["cik"]) if pd.notna(v)})
    dernier_util = {}
    for r in u.itertuples():
        b = base_symbole(r.symbole).replace(".", "-").upper()
        if b not in dernier_util or r.dernier > dernier_util[b][0]:
            dernier_util[b] = (r.dernier, cik_s.get(r.symbole))
    for r in m.itertuples():
        f = fichiers.get(r.base)
        if f is None:
            continue
        c_der, c_moi = dernier_util.get(r.base, (None, None))[1], cik_s.get(r.symbole)
        if pd.notna(c_der) and pd.notna(c_moi) and int(c_der) != int(c_moi):
            ctl.append((r.symbole, 0.0, "rejete_homonyme"))
            continue
        d = pd.read_parquet(f)
        d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
        mm = SUFFIXE.match(r.symbole)
        if mm:
            coupe = pd.Period(mm.group(2)[:4] + "-" + mm.group(2)[4:], "M").to_timestamp(how="end")
            # symbole repris ensuite par une autre société : si le fichier continue bien après la sortie, il porte
            # l'historique du repreneur (LSI Corp 2014 ← Life Storage, cours ×9 : audit v5 P2)
            if len(d) and d["date"].max() > coupe + pd.Timedelta(days=90):
                # le fichier continue après la sortie : s'il cote SANS interruption autour de la sortie, c'est une
                # seule société qui n'est pas sortie (le repreneur du symbole) → rejet ; s'il y a un trou (≥ 20 jours),
                # le fichier enchaîne l'ancienne société puis la nouvelle → la partie ancienne est gardée
                autour = d[(d["date"] > r.dernier - pd.Timedelta(days=30)) & (d["date"] <= r.dernier + pd.Timedelta(days=120))]
                trous = autour["date"].sort_values().diff().dt.days
                if len(autour) > 10 and not (trous >= 20).any():
                    ctl.append((r.symbole, 0.0, "rejete_autre_societe"))
                    continue
            d = d[d["date"] <= coupe]
        attendu = max(1.0, (r.dernier - r.premier).days * 252 / 365)
        cov = ((d["date"] >= r.premier) & (d["date"] <= r.dernier)).sum() / attendu
        ok = cov >= seuil and len(d) > 0
        ctl.append((r.symbole, round(float(cov), 3), "valide" if ok else "rejete"))
        if ok:
            cle = "T:" + r.symbole
            sorties.append(_format(d, cle))
            sym2cle[r.symbole] = cle
    prix = pd.concat(sorties, ignore_index=True) if sorties else pd.DataFrame(columns=["date", "ticker", "o", "c", "cs",
                                                                                        "v", "split"])
    return prix, sym2cle, pd.DataFrame(ctl, columns=["symbole", "couverture", "statut"])
