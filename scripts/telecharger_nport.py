"""SEC Form N-PORT Data Sets (plan/10 E13) : positions mensuelles des fonds, depuis 2019 T4, un zip par trimestre
(240-440 Mo). Page : https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets
Sortie : donnees/brut/sec_nport/<AAAA>q<T>_nport.zip (lien vers le disque T7) ; une ligne par fichier dans
journal_sources.jsonl (telecharger_sources.obtenir). Un fichier à la fois ; reprise : fichier présent = pas redemandé.
Datation à l'intégration : N-PORT est public 60 jours après la fin du trimestre (seul le 3e mois est publié)."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import telecharger_sources as t  # noqa: E402
from ig import chemin  # noqa: E402

PAGE = "https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets"


def main():
    base = chemin("donnees", "brut")
    liens = sorted(set(re.findall(r'href="([^"]*nport[^"]*\.zip)"', t.S.get(PAGE, timeout=60).text)))
    print("%d fichiers" % len(liens), flush=True)
    for l in liens:
        f = os.path.join(base, "sec_nport", os.path.basename(l))
        print(os.path.basename(l), t.obtenir("https://www.sec.gov" + l, f, base, sec=True), flush=True)


if __name__ == "__main__":
    main()
