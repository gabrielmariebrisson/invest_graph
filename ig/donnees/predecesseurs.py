"""Réorganisations en holding (nouveau CIK sans historique) : rattachement de l'historique de l'ancien CIK.

donnees/brut/sp500/predecesseurs.csv liste les couples (cik_nouveau, cik_ancien) vérifiés. fusionner() recopie sous
le nouveau CIK les lignes de l'ancien dont la date est ANTÉRIEURE à la première date propre au nouveau CIK, maillon
par maillon (chaîne Avago → Broadcom Ltd → Broadcom Inc). Les dates de disponibilité ne changent pas : aucune fuite.
"""
from __future__ import annotations

import os

import pandas as pd

from ig import chemin

FICHIER = chemin("donnees", "brut", "sp500", "predecesseurs.csv")


def charger():
    if not os.path.exists(FICHIER):
        return pd.DataFrame(columns=["symbole", "cik_nouveau", "cik_ancien"])
    return pd.read_csv(FICHIER, comment="#")


def anciens():
    return set(charger()["cik_ancien"].astype(int))


def fusionner(df, col_date, col_cik="cik"):
    p = charger().drop_duplicates(["cik_nouveau", "cik_ancien"])
    ajouts = []
    for nouveau, g in p.groupby("cik_nouveau", sort=False):
        courant = df[df[col_cik] == nouveau]
        debut = courant[col_date].min() if len(courant) else pd.Timestamp.max
        for ancien in g["cik_ancien"]:                 # du maillon le plus récent au plus ancien
            a = df[(df[col_cik] == ancien) & (df[col_date] < debut)].copy()
            if len(a):
                a[col_cik] = nouveau
                ajouts.append(a)
                debut = min(debut, a[col_date].min())
    return pd.concat([df] + ajouts, ignore_index=True) if ajouts else df
