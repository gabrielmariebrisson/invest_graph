"""SEC Insider Transactions Data Sets (formulaires 3, 4, 5 structurés), 2006 T1 → dernier trimestre publié.
Source : https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets (8 à 17 Mo par trimestre).
Usage (BASES_MANQUANTES §3.1, DEC-82) : arête « dirigeants communs » et colonnes d'achats d'initiés.
Sortie : donnees/brut/sec_insiders/<AAAA>q<T>_form345.zip ; journal : donnees/brut/journal_sources.jsonl"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import telecharger_sources as t  # noqa: E402
from ig import chemin  # noqa: E402

PAGE = "https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets"


def main():
    base = chemin("donnees", "brut")
    html = t.S.get(PAGE, timeout=60).text
    urls = {q: u for u, q in re.findall(r'(/files/[^"]+?(\d{4}q\d)_form345\.zip)', html)}
    print("%d trimestres publiés" % len(urls), flush=True)
    for q in sorted(urls):
        dest = os.path.join(base, "sec_insiders", q + "_form345.zip")
        print(q, t.obtenir("https://www.sec.gov" + urls[q], dest, base, sec=True), flush=True)


if __name__ == "__main__":
    main()
