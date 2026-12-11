"""Vérifie chaque « split » Yahoo de rapport non rond (scissions enregistrées comme des splits) contre le nombre
d'actions publié par la SEC avant et après la date. Sortie : resultats/verification/verification_splits.csv
(à relire ; les décisions vont dans donnees/brut/sp500/splits_corriges.csv)."""
import os
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees import prix  # noqa: E402


def rond(x):
    f = Fraction(x).limit_denominator(20)
    return abs(float(f) - x) < 1e-3 and f.numerator <= 20 and f.denominator <= 20


def main():
    a = prix.charger_actions(chemin(charger_config()["donnees"]["prix"]))
    s = a[a["split"].notna() & (a["split"] != 1) & (a["split"] != 0)][["ticker", "date", "split"]].copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s[(s["date"] >= "2008-01-01") & ~s["split"].map(rond)]
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet")).drop_duplicates("symbole")
    cik_de = dict(zip(u["symbole"], u["cik"]))
    f = pd.read_parquet(chemin("donnees", "derive", "sec_faits.parquet"))
    f = f[f["cle"].isin(["sh_dei", "sh"])].copy()
    f["fin"] = pd.to_datetime(f["fin"])
    out = []
    for r in s.itertuples():
        cik = cik_de.get(r.ticker)
        g = f[f["cik"] == cik] if cik is not None and not pd.isna(cik) else f.iloc[:0]
        avant = g[(g["fin"] < r.date) & (g["fin"] >= r.date - pd.DateOffset(months=7))].sort_values("fin")
        apres = g[(g["fin"] > r.date) & (g["fin"] <= r.date + pd.DateOffset(months=7))].sort_values("fin")
        n0 = avant["valeur"].iloc[-1] if len(avant) else np.nan
        n1 = apres["valeur"].iloc[0] if len(apres) else np.nan
        obs = n1 / n0 if n0 and n1 else np.nan
        if not np.isfinite(obs):
            verdict = "à vérifier (pas de comptes SEC autour)"
        elif abs(np.log(obs / r.split)) < np.log(1.15):
            verdict = "vrai split"
        elif abs(np.log(obs)) < np.log(1.15):
            verdict = "scission ou distribution : actions inchangées (split vrai = 1)"
        else:
            verdict = "à vérifier (variation SEC ≠ split et ≠ 1)"
        out.append({"ticker": r.ticker, "date": r.date.date(), "split_yahoo": round(r.split, 5),
                    "actions_avant_M": n0 / 1e6, "actions_apres_M": n1 / 1e6, "variation_sec": obs, "verdict": verdict})
    d = pd.DataFrame(out)
    d.to_csv(chemin("resultats", "verification", "verification_splits.csv"), index=False)
    pd.set_option("display.width", 220)
    print(d["verdict"].value_counts().to_string())
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
