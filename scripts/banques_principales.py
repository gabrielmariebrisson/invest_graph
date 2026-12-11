"""Holding du Y-9C (nœud banque) → sa banque commerciale principale dans les Call Reports (DEC-84).

Les noms diffèrent (Citigroup → Citibank, KeyCorp → KeyBank, BB&T → Branch Banking and Trust) : motif explicite par
holding, puis, chaque trimestre, la PLUS GRANDE banque dont le nom correspond (suit les changements de nom et les
fusions de filiales). Sortie : donnees/derive/banque_principale.parquet (rssd_holding, fin_trimestre, rssd_banque,
nom_banque), à relire ; résumé à l'écran.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

MOTIFS = {
    "AMERICAN EXPRESS": r"^AMERICAN EXPRESS (NATIONAL BANK|CENTURION BANK|BANK, FSB)",
    "JPMORGAN CHASE & CO": r"^JPMORGAN CHASE BANK, (NATIONAL ASSOCIATION|N\.A\.)$",
    "COMERICA": r"^COMERICA BANK",
    "FIFTH THIRD": r"^FIFTH THIRD BANK",
    "M&T BANK": r"^(MANUFACTURERS AND TRADERS TRUST|M&T BANK)",
    "BANK OF AMERICA": r"^BANK OF AMERICA, (NATIONAL ASSOCIATION|N\.A\.)",
    "NORTHERN TRUST": r"^(THE )?NORTHERN TRUST COMPANY",
    "KEYCORP": r"^KEYBANK",
    "TRUIST": r"^(TRUIST BANK|BRANCH BANKING AND TRUST)",
    "STATE STREET": r"^STATE STREET BANK AND TRUST",
    "PNC FINANCIAL": r"^PNC BANK",
    "RAYMOND JAMES": r"^RAYMOND JAMES BANK",
    "SUNTRUST": r"^SUNTRUST BANK",
    "CITIZENS FINANCIAL": r"^CITIZENS BANK, (NATIONAL ASSOCIATION|N\.A\.)",
    "AMERIPRISE": r"^AMERIPRISE",
    "CITIGROUP": r"^CITIBANK, (N\.A\.|NATIONAL ASSOCIATION)",
    "GOLDMAN SACHS": r"^GOLDMAN SACHS BANK USA",
    "MORGAN STANLEY": r"^MORGAN STANLEY (BANK|PRIVATE BANK)",
    "HUDSON CITY": r"^HUDSON CITY SAVINGS BANK",
    "CAPITAL ONE": r"^CAPITAL ONE, (NATIONAL ASSOCIATION|N\.A\.)",
    "E*TRADE": r"^E\*TRADE BANK",
    "METLIFE": r"^METLIFE BANK",
    "REGIONS": r"^REGIONS BANK",
    "PEOPLE'S UNITED": r"^PEOPLE'S UNITED BANK",
    "DISCOVER": r"^DISCOVER BANK",
    "U.S. BANCORP": r"^U\.? ?S\.? BANK,? (NATIONAL ASSOCIATION|N\.A\.)",
}


def main():
    rc = pd.read_csv(chemin("donnees", "derive", "rssd_cik.csv"))
    cb = pd.read_parquet(chemin("donnees", "derive", "call_banques.parquet"),
                         columns=["rssd", "nom", "fin_trimestre", "actifs"])
    cb["NOM"] = cb["nom"].str.upper().str.strip()
    lignes, resume = [], []
    for h in rc.itertuples():
        cle = next((k for k in MOTIFS if k in h.nom_y9c.upper()), None)
        if cle is None:
            resume.append((h.nom_y9c, "aucun motif", 0, ""))
            continue
        m = cb[cb["NOM"].str.contains(MOTIFS[cle], regex=True, na=False)]
        m = m.sort_values("actifs").drop_duplicates("fin_trimestre", keep="last")
        for r in m.itertuples():
            lignes.append((int(h.rssd), r.fin_trimestre, int(r.rssd), r.nom))
        noms = " | ".join(m.sort_values("fin_trimestre")["nom"].drop_duplicates().tolist()[:3])
        resume.append((h.nom_y9c, "%s → %s" % (m["fin_trimestre"].min().date(), m["fin_trimestre"].max().date())
                       if len(m) else "AUCUNE BANQUE", len(m), noms))
    out = pd.DataFrame(lignes, columns=["rssd_holding", "fin_trimestre", "rssd_banque", "nom_banque"])
    out.to_parquet(chemin("donnees", "derive", "banque_principale.parquet"), index=False)
    print(pd.DataFrame(resume, columns=["holding", "periode", "trimestres", "banques"]).to_string(index=False))


if __name__ == "__main__":
    main()
