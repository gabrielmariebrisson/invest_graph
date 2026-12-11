"""Call Reports FFIEC (banques commerciales, téléchargés à la main par l'utilisateur le 28/11/2026, DEC-84)
→ donnees/derive/call_banques.parquet : un état par banque (IDRSSD) et par trimestre.

Deux lots, dans donnees/brut/call_reports/ :
  sous_ensemble/<AAAA>/  « Subset of Schedules », 2001 → 2026, tous les trimestres, une partie des rubriques ; les
                         fichiers « (i of n) » découpent les COLONNES (mêmes lignes) ; 2e ligne = libellés
  trimestres/<MMJJAAAA>/ « All Schedules », 2001 T1 → 2026 T3, toutes les annexes (fonds propres : RC-R jusqu'en
                         2013, RC-R IA / IB en 2014, RC-R I ensuite)
Rubriques : actifs RCFD2170 | RCON2170 ; dépôts RCON2200 + RCFN2200 ; fonds propres RCFD3210 | RCON3210 ;
trimestres complets seulement : prêts RCFD2122 | RCON2122 (RC-C I), Tier 1 RCFA7206 | RCOA7206 (RC-R I), dépôts
non assurés estimés RCON5597 (RC-O). Datation : fin de trimestre + 60 jours (dépôt à 30 jours, marge de prudence).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

BASE = chemin("donnees", "brut", "call_reports")
ID = ["Reporting Period End Date", "IDRSSD"]
DESCR = ["Financial Institution Name", "Financial Institution City", "Financial Institution State"]


def _lire(f, garder):
    tete = open(f, encoding="latin-1").readline().rstrip("\r\n").split("\t")
    tete = [c.strip('"') for c in tete]
    pos = [i for i, c in enumerate(tete) if c in set(ID) | set(garder)]
    cols = [tete[i] for i in pos]
    if not (set(cols) - set(ID)):                     # aucune rubrique voulue dans ce fichier
        return None
    d = pd.read_csv(f, sep="\t", dtype=str, skiprows=[1], encoding="latin-1", usecols=pos, quoting=3)
    d.columns = cols                                  # en-têtes parfois entre guillemets : lus par position
    return d.apply(lambda s: s.str.strip('"').str.strip())


def _fusion(fichiers, garder, cles=ID):
    morceaux = [m for m in (_lire(f, garder) for f in fichiers) if m is not None]
    if not morceaux:
        return pd.DataFrame(columns=cles)
    d = morceaux[0]
    for m in morceaux[1:]:
        m = m[[c for c in m.columns if c in cles or c not in d.columns]]
        d = d.merge(m, on=cles, how="outer")
    return d


def _num(d, *cols):
    out = pd.Series(np.nan, index=d.index)
    for c in cols:
        if c in d.columns:
            out = out.fillna(pd.to_numeric(d[c].str.rstrip("%"), errors="coerce"))   # ratios : « 15.26% »
    return out


def _ratio(d, *cols):
    """Ratio en fraction : « 15.26% » (2015 →) divisé par 100, « 0.0874 » (→ 2014) tel quel."""
    out = pd.Series(np.nan, index=d.index)
    for c in cols:
        if c in d.columns:
            v = d[c].astype("string")
            pct = v.str.endswith("%").fillna(False)
            x = pd.to_numeric(v.str.rstrip("%"), errors="coerce")
            out = out.fillna(x.where(~pct, x / 100))
    return out


def main():
    garde_s = DESCR + ["RCFD2170", "RCON2170", "RCON2200", "RCFN2200", "RCFD3210", "RCON3210"]
    S = []
    for rep in sorted(glob.glob(os.path.join(BASE, "sous_ensemble", "*"))):
        fs = [f for f in sorted(glob.glob(os.path.join(rep, "*.txt"))) if "Readme" not in f]
        S.append(_fusion(fs, garde_s))
    s = pd.concat(S, ignore_index=True)
    garde_t = ["RCFD2122", "RCON2122", "RCFA7206", "RCOA7206", "RCFD7206", "RCON7206", "RCON5597",
               "RCFD1754", "RCON1754", "RCFD1771", "RCON1771", "RCFD1772", "RCON1772", "RCFD1773", "RCON1773"]
    T = []
    for rep in sorted(glob.glob(os.path.join(BASE, "trimestres", "*"))):
        fs = [f for f in sorted(glob.glob(os.path.join(rep, "*.txt")))
              if any(k in os.path.basename(f) for k in ("Schedule RCCI ", "Schedule RCO ", "Schedule RCR ", "Schedule RCB ",
                                                        "Schedule RCRI ", "Schedule RCRIA ", "Schedule RCRIB "))]
        x = _fusion(fs, garde_t, ["IDRSSD"])       # annexes trimestrielles : date = nom du dossier (MMJJAAAA)
        x["Reporting Period End Date"] = str(pd.to_datetime(os.path.basename(rep), format="%m%d%Y").date())
        T.append(x)
    t = pd.concat(T, ignore_index=True)
    s["Reporting Period End Date"] = pd.to_datetime(s["Reporting Period End Date"], format="mixed",
                                                    errors="coerce").dt.date.astype(str)
    d = s.merge(t, on=ID, how="left")
    k = 1000.0                                                      # milliers de dollars → dollars
    out = pd.DataFrame({
        "rssd": pd.to_numeric(d["IDRSSD"], errors="coerce"),
        "nom": d["Financial Institution Name"], "ville": d["Financial Institution City"],
        "etat": d["Financial Institution State"],
        "fin_trimestre": pd.to_datetime(d["Reporting Period End Date"], format="mixed", errors="coerce"),
        "actifs": _num(d, "RCFD2170", "RCON2170") * k,
        "depots": (_num(d, "RCON2200") + _num(d, "RCFN2200").fillna(0)) * k,
        "fonds_propres": _num(d, "RCFD3210", "RCON3210") * k,
        "prets": _num(d, "RCFD2122", "RCON2122") * k,
        "tier1": _ratio(d, "RCFA7206", "RCOA7206", "RCFD7206", "RCON7206"),   # RC-R (→ 2014), RC-R I (2015 →)
        "non_assures": _num(d, "RCON5597").where(lambda x: x > 0) * k,    # 0 = non rempli (2001 : 0 partout)
        # DEC-89 : pertes latentes sur titres (RC-B) = juste valeur − coût amorti, AFS (1773 − 1772) + HTM (1771 − 1754)
        "pertes_latentes": ((_num(d, "RCFD1773", "RCON1773") - _num(d, "RCFD1772", "RCON1772")).fillna(0)
                            + (_num(d, "RCFD1771", "RCON1771") - _num(d, "RCFD1754", "RCON1754")).fillna(0)) * k})
    out = out.dropna(subset=["rssd", "fin_trimestre", "actifs"])
    out["rssd"] = out["rssd"].astype(int)
    out = out.drop_duplicates(["rssd", "fin_trimestre"], keep="last")
    out["visible"] = out["fin_trimestre"] + pd.Timedelta(days=60)
    out.to_parquet(chemin("donnees", "derive", "call_banques.parquet"), index=False)
    print("%d banques, %d trimestres (%s → %s) ; dépôts non assurés connus : %s → ; Tier 1 connu : %s →" % (
        out["rssd"].nunique(), out["fin_trimestre"].nunique(), out["fin_trimestre"].min().date(),
        out["fin_trimestre"].max().date(), out.loc[out["non_assures"].notna(), "fin_trimestre"].min(),
        out.loc[out["tier1"].notna(), "fin_trimestre"].min()), flush=True)


if __name__ == "__main__":
    main()
