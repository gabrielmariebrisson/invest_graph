"""Cours Yahoo (yfinance) des membres du S&P 500 et séries de marché.

Pour chaque symbole Yahoo : date, o (ouverture ajustée dividendes + splits), c (clôture ajustée), cs (clôture
ajustée des seuls splits, celle que publie Yahoo), v (volume), split (ratio du jour, 1 sinon).
La capitalisation se reconstruit avec cs × (splits postérieurs) × nombre d'actions publié à la date (capitalisation.py).
"""
from __future__ import annotations

import glob
import json
import os
import time
import warnings
from datetime import datetime, timezone

import pandas as pd

from ig import chemin

DOSSIER = chemin("donnees", "brut", "prix")
SERIES_MARCHE = {"^SP500TR": "sp_tr", "^GSPC": "sp", "^VIX": "vix", "^IRX": "irx", "^TNX": "tnx",
                 "EURUSD=X": "eurusd"}


def _yf(tickers, debut, fin=None):
    import yfinance as yf
    warnings.filterwarnings("ignore")
    d = yf.download(tickers, start=debut, end=fin, auto_adjust=False, actions=True, progress=False,
                    group_by="ticker", threads=True, timeout=30)
    lignes = []
    for t in tickers:
        if isinstance(d.columns, pd.MultiIndex):
            if t not in d.columns.get_level_values(0):
                continue
            x = d[t]
        else:
            x = d
        x = x.dropna(subset=["Close"])
        if not len(x):
            continue
        f = (x["Adj Close"] / x["Close"]).where(x["Close"] > 0)
        sp = x["Stock Splits"] if "Stock Splits" in x else 0.0
        idx = x.index.tz_localize(None) if x.index.tz is not None else x.index
        lignes.append(pd.DataFrame({"date": idx, "ticker": t, "o": (x["Open"] * f).values,
                                    "c": x["Adj Close"].values, "cs": x["Close"].values,
                                    "v": x["Volume"].values,
                                    "split": pd.Series(sp, index=x.index).replace(0, 1.0).fillna(1.0).values}))
    return pd.concat(lignes, ignore_index=True) if lignes else None


def _journal(info):
    os.makedirs(DOSSIER, exist_ok=True)
    with open(os.path.join(DOSSIER, "journal.jsonl"), "a") as f:
        f.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(), **info}) + "\n")


def telecharger(tickers, debut, lot=60, pause=1.0, dossier=None):
    """Par lots, avec reprise : un symbole déjà demandé n'est pas redemandé."""
    DOSSIER = dossier or globals()["DOSSIER"]
    os.makedirs(DOSSIER, exist_ok=True)
    fait_p = os.path.join(DOSSIER, "demandes.json")
    fait = set(json.load(open(fait_p))) if os.path.exists(fait_p) else set()
    reste = sorted(set(tickers) - fait)
    n0 = len(glob.glob(os.path.join(DOSSIER, "actions_*.parquet")))
    for i in range(0, len(reste), lot):
        bloc = reste[i:i + lot]
        for essai in range(4):
            try:
                df = _yf(bloc, debut)
                break
            except Exception as e:  # pragma: no cover - réseau
                print("  erreur yfinance (%s), nouvel essai" % e, flush=True)
                time.sleep(10 * (essai + 1))
        else:
            continue
        if df is not None:
            df.to_parquet(os.path.join(DOSSIER, "actions_%04d.parquet" % (n0 + i // lot)))
        fait |= set(bloc)
        json.dump(sorted(fait), open(fait_p, "w"))
        print("  cours : %d / %d (%d avec cours dans ce lot)" % (i + len(bloc), len(reste),
                                                                 0 if df is None else df["ticker"].nunique()),
              flush=True)
        time.sleep(pause)
    _journal({"source": "yfinance_actions", "demandes": len(tickers), "nouveaux": len(reste)})


def telecharger_marche(debut, dossier=None):
    dossier = dossier or DOSSIER
    os.makedirs(dossier, exist_ok=True)
    df = _yf(list(SERIES_MARCHE), debut)
    df["ticker"] = df["ticker"].map(SERIES_MARCHE)
    df.to_parquet(os.path.join(dossier, "marche.parquet"))
    _journal({"source": "yfinance_marche", "series": sorted(df["ticker"].unique().tolist())})
    return df


def charger_actions(dossier=None):
    fichiers = sorted(glob.glob(os.path.join(dossier or DOSSIER, "actions_*.parquet")))
    return pd.concat([pd.read_parquet(p) for p in fichiers], ignore_index=True)


def charger_marche(dossier=None):
    return pd.read_parquet(os.path.join(dossier or DOSSIER, "marche.parquet"))
