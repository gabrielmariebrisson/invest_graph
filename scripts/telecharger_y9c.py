"""FR Y-9C (comptes consolidés des holdings bancaires), archive de la Fed de Chicago : 2009 T1 → 2021 T1.
Après 2021 T1, la Fed de Chicago ne publie plus ; la suite est sur https://www.ffiec.gov/npw/FinancialReport/
FinancialDataDownload, protégée par un CAPTCHA : téléchargement à la main par l'utilisateur (DEC-82), fichiers à
déposer dans donnees/brut/y9c/ sous le même nom bhcfAAMM.csv (ou leur nom FFIEC d'origine).
Sortie : donnees/brut/y9c/bhcfAAMM.csv ; journal : donnees/brut/journal_sources.jsonl"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import telecharger_sources as t  # noqa: E402
from ig import chemin  # noqa: E402

BASE = "https://www.chicagofed.org/~/media/others/banking/financial-institution-reports/bhc-data/"


def main():
    base = chemin("donnees", "brut")
    t.S.headers["User-Agent"] = "Mozilla/5.0 (Macintosh) invest_graphe recherche-simulation"
    for an in range(2009, 2022):
        for mois in ("03", "06", "09", "12"):
            if (an, mois) > (2021, "03"):
                break
            f = "bhcf%02d%s.csv" % (an % 100, mois)
            print(f, t.obtenir(BASE + f, os.path.join(base, "y9c", f), base), flush=True)


if __name__ == "__main__":
    main()
