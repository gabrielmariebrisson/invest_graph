"""Chaîne complète de reconstruction du panneau (DEC-65 à DEC-67) : CIK des radiés, comptes SEC, en-têtes 10-K,
correspondance PERMNO, contrôle des classes d'actions, panneau. Journal : resultats/journaux/reconstruction.log"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd  # noqa: E402

from ig import charger_config, chemin  # noqa: E402

PY = sys.executable


def etape(nom, f):
    t = time.time()
    print("== %s" % nom, flush=True)
    f()
    print("   terminé en %.0f s" % (time.time() - t), flush=True)


def lancer(script, cwd=None):
    subprocess.run([PY, "-u", "-W", "ignore", script], check=True, cwd=cwd)


def ciks():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    s = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    # CIK manuels aussi (30/11/2026 : 21st Century Fox, CIK 1308161, membre via symboles_dates.csv, n'était ni dans
    # l'univers ni dans les sorties → aucun compte SEC → aucune capitalisation sur 156 mois)
    m = pd.read_csv(chemin("donnees", "brut", "sp500", "cik_manuels.csv"), comment="#")
    return set(u["cik"].dropna().astype(int)) | set(s["cik"].dropna().astype(int)) | set(m["cik"].dropna().astype(int))


def sec_faits():
    from ig.donnees import sec, predecesseurs
    f = sec.extraire(chemin("donnees", "brut", "sec"), ciks() | predecesseurs.anciens())
    f = predecesseurs.fusionner(f, "fin")
    f.to_parquet(chemin("donnees", "derive", "sec_faits.parquet"))
    print("   comptes SEC : %d faits, %d sociétés" % (len(f), f["cik"].nunique()), flush=True)


def entetes():
    from ig.donnees import entetes as e, predecesseurs
    d = e.construire(ciks() | predecesseurs.anciens())
    d = predecesseurs.fusionner(d, "date")
    d.to_parquet(e.SORTIE)
    print("   en-têtes 10-K : %d dépôts, %d sociétés" % (len(d), d["cik"].nunique()), flush=True)


def panneau():
    from ig.donnees import panneau as pn
    m = pn.construire(charger_config(), verbose=True)
    print("   panneau : %d mois, %d entités, %d attributs" % (len(m["mois"]), len(m["tickers"]), len(m["colonnes"])),
          flush=True)
    for k in ("tiingo", "source_cap", "couverture_aretes", "secteur_repli_sic_actuel"):
        print("   %s : %s" % (k, m.get(k)), flush=True)


if __name__ == "__main__":
    if "--depuis-permno" not in sys.argv and "--depuis-sec" not in sys.argv:
        etape("CIK et sorties des radiés", lambda: lancer(chemin("scripts", "recuperer_sorties.py")))
    if "--depuis-permno" not in sys.argv:
        etape("comptes SEC", sec_faits)
        etape("en-têtes 10-K (secteurs et villes datés)", entetes)
    etape("correspondance PERMNO", lambda: lancer("correspondance_permno.py", cwd=chemin("scripts")))
    etape("contrôle des classes d'actions", lambda: lancer("verifier_classes.py", cwd=chemin("scripts")))
    etape("panneau", panneau)
