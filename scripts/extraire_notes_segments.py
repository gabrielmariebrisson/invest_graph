"""Segments d'activité et dérivés de couverture dans les Notes SEC (donnees/brut/sec_notes, 2009 → 2026).

Pour chaque dépôt 10-K / 10-Q d'un membre :
- segments : chiffre d'affaires et résultat opérationnel par segment (axe BusinessSegments / StatementBusinessSegments),
  pour mesurer la diversification (nombre de segments, concentration du CA, dispersion des marges) ;
- dérivés : montant notionnel par type de risque (axe DerivativeInstrumentRisk : change, taux, matières premières),
  pour les canaux économiques (plan/09 §6) ;
datés par l'acceptation du dépôt. Sortie : donnees/derive/notes_segments.parquet
(adsh, cik, accepted, form, tag, ddate, qtrs, uom, value, segments, axe, membre).
"""
import glob
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from extraire_notes_liens import axes_de, ciks_membres, ouvrir  # noqa: E402

AXES = {"BusinessSegments", "StatementBusinessSegments", "DerivativeInstrumentRisk"}
TAGS_SEG = {"Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "OperatingIncomeLoss",
            "SegmentReportingInformationOperatingIncomeLoss", "SegmentReportingInformationRevenue"}
TAGS_DER = {"DerivativeNotionalAmount", "DerivativeAssetNotionalAmount", "DerivativeLiabilityNotionalAmount",
            "NotionalAmountOfDerivatives", "NotionalAmountOfForeignCurrencyDerivatives",
            "NotionalAmountOfInterestRateDerivatives", "DerivativeFairValueOfDerivativeNet"}


def un_trimestre(f, ciks):
    z = zipfile.ZipFile(f)
    sub = pd.read_csv(ouvrir(z, "sub.tsv"), sep="\t", dtype=str, usecols=["adsh", "cik", "form", "accepted"])
    sub = sub[sub["cik"].astype(int).isin(ciks) & sub["form"].isin(["10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT"])]
    if sub.empty:
        return pd.DataFrame()
    dim = pd.read_csv(ouvrir(z, "dim.tsv"), sep="\t", dtype=str, on_bad_lines="skip")
    dim["axes"] = dim["segments"].map(axes_de)
    dim = dim[dim["axes"].map(lambda l: any(a in AXES for a, _ in l))]
    seg = dict(zip(dim["dimhash"], dim["segments"]))
    ad = set(sub["adsh"])
    tags = TAGS_SEG | TAGS_DER
    morceaux = []
    for ch in pd.read_csv(ouvrir(z, "num.tsv"), sep="\t", dtype=str, chunksize=2_000_000, on_bad_lines="skip",
                          usecols=["adsh", "tag", "ddate", "qtrs", "uom", "dimh", "value"]):
        ch = ch[ch["adsh"].isin(ad) & ch["dimh"].isin(seg) & ch["tag"].isin(tags)]
        if len(ch):
            morceaux.append(ch)
    if not morceaux:
        return pd.DataFrame()
    n = pd.concat(morceaux, ignore_index=True)
    n["segments"] = n["dimh"].map(seg)
    lignes = []
    for r in n.itertuples(index=False):
        for a, m in axes_de(r.segments):
            if a in AXES:
                lignes.append((r.adsh, r.tag, r.ddate, r.qtrs, r.uom, r.value, r.segments, a, m))
                break
    d = pd.DataFrame(lignes, columns=["adsh", "tag", "ddate", "qtrs", "uom", "value", "segments", "axe", "membre"])
    d = d.merge(sub, on="adsh")
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    return d


def main():
    ciks = ciks_membres()
    dest = chemin("donnees", "derive", "notes_segments")
    os.makedirs(dest, exist_ok=True)
    for f in sorted(glob.glob(chemin("donnees", "brut", "sec_notes", "*.zip"))):
        out = os.path.join(dest, os.path.basename(f).replace(".zip", ".parquet"))
        if os.path.exists(out):
            continue
        try:
            d = un_trimestre(f, ciks)
        except Exception as e:  # archive abîmée : on continue
            print("  ERREUR", os.path.basename(f), repr(e)[:150], flush=True)
            continue
        d.to_parquet(out, index=False)
        print("  %s : %d faits" % (os.path.basename(f), len(d)), flush=True)
    tout = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(os.path.join(dest, "*.parquet")))],
                     ignore_index=True)
    tout.to_parquet(chemin("donnees", "derive", "notes_segments.parquet"), index=False)
    print("total : %d faits, %d sociétés ; %s" % (len(tout), tout["cik"].nunique(),
                                                   tout["axe"].value_counts().to_dict()), flush=True)


if __name__ == "__main__":
    main()
