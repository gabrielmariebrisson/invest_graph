"""Prédécesseurs des sociétés réorganisées en holding (nouveau CIK sans historique : Exxon 2026, Alphabet 2015,
Disney 2019, Cigna 2018…). Pour chaque symbole « actuel » dont le CIK ne dépose des 10-K/10-Q que bien après son
entrée dans la période utile, on cherche, parmi TOUTES les entités de la SEC, celle dont les 10-K/10-Q portent le
ticker en préfixe et dont les dépôts s'arrêtent au plus près du premier dépôt de la holding.
Sortie : donnees/brut/sp500/predecesseurs.csv (à relire avant usage ; colonne « valide » à mettre à 0 si faux).
"""
import os
import sys
import zipfile

import orjson
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402

CFG = charger_config()


def depots(z, noms, cik):
    f = "CIK%010d.json" % cik
    if f not in noms:
        return None, []
    d = orjson.loads(z.read(f))
    bl = [d["filings"]["recent"]] + [orjson.loads(z.read(x["name"])) for x in d["filings"].get("files", [])
                                     if x["name"] in noms]
    return d, [(fo, dt, doc) for b in bl for fo, dt, doc in zip(b["form"], b["filingDate"], b["primaryDocument"])
               if fo in ("10-K", "10-Q")]


def main():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    z = zipfile.ZipFile(chemin(CFG["donnees"]["sec"], "submissions.zip"))
    noms = set(z.namelist())
    cibles = {}
    for r in u[u["mode"].isin(["actuel", "renomme"]) & u["cik"].notna()].itertuples():
        d, dep = depots(z, noms, int(r.cik))
        debut = min((dt for _, dt, _ in dep), default=None)
        besoin = max(r.premier, pd.Timestamp("2010-01-01"))
        if debut is None or pd.Timestamp(debut) > besoin + pd.Timedelta(days=400):
            cibles[r.symbole.lower().replace(".", "")] = (r.symbole, int(r.cik), debut, d.get("name") if d else None)
    # une passe sur toutes les entités : préfixes des documents 10-K / 10-Q
    cands = {k: [] for k in cibles}
    for n in noms:
        if not n.startswith("CIK") or "-submissions-" in n:
            continue
        d = orjson.loads(z.read(n))
        r = d.get("filings", {}).get("recent", {})
        prefs = {doc.split("-")[0].lower() for fo, doc in zip(r.get("form", []), r.get("primaryDocument", []))
                 if fo in ("10-K", "10-Q") and "-" in doc}
        for k in prefs & set(cibles):
            if int(d["cik"]) != cibles[k][1]:
                dates = [dt for fo, dt in zip(r.get("form", []), r.get("filingDate", [])) if fo in ("10-K", "10-Q")]
                cands[k].append((int(d["cik"]), d.get("name"), min(dates), max(dates)))
    lignes = []
    for k, (sym, cik_n, debut_n, nom_n) in cibles.items():
        best = None
        for cik_a, nom_a, d0, d1 in cands[k]:
            if debut_n and d1 > debut_n:                       # l'ancien doit s'arrêter avant le nouveau
                continue
            ecart = abs((pd.Timestamp(debut_n or "2026-11-13") - pd.Timestamp(d1)).days)
            if best is None or ecart < best[-1]:
                best = (cik_a, nom_a, d0, d1, ecart)
        lignes.append({"symbole": sym, "cik_nouveau": cik_n, "nom_nouveau": nom_n, "premier_depot_nouveau": debut_n,
                       "cik_ancien": best[0] if best else None, "nom_ancien": best[1] if best else None,
                       "depots_ancien": "%s → %s" % (best[2], best[3]) if best else None,
                       "ecart_jours": best[4] if best else None,
                       "valide": int(bool(best) and best[4] <= 200)})
    df = pd.DataFrame(lignes).sort_values("symbole")
    df.to_csv(chemin("donnees", "brut", "sp500", "predecesseurs.csv"), index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
