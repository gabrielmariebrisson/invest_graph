"""Formulaires 3, 4 et 5 BRUTS d'EDGAR, 2003 T1 → 2005 T4 (plan/10 E1) : les « Insider Transactions Data Sets » de la
SEC (telecharger_insiders.py) ne commencent qu'en 2006 T1. Dépôt XML obligatoire depuis le 30/06/2003 : avant, la
plupart des formulaires étaient sur papier (absents d'EDGAR).

Pour chaque trimestre : index master.idx (CIK|société|formulaire|date|fichier) ; on garde les formulaires 3, 4, 5
(et /A) déposés sous le CIK d'une société de l'univers (univers_symboles.parquet : le dépôt est indexé à la fois sous
l'émetteur et sous le déclarant). Chaque dépôt complet (.txt, XML inclus) est rangé dans des lots zip de 500 :
donnees/brut/sec_form4_brut/<AAAA>q<T>_<nnn>.zip (lien vers le disque T7), écrits en .part puis renommés ; index
<AAAA>q<T>_index.csv (cik, forme, depot, fichier). Reprise : un dépôt déjà dans un lot complet n'est pas redemandé. 6 fils, ≤ 8 requêtes/s au total (politique de la SEC : ≤ 10), User-Agent générique de config.yaml.
Lecture (à écrire) : même format que les tables NONDERIV_TRANS / REPORTINGOWNER des jeux 2006+ ; dater par la date
de dépôt (colonne date de master.idx), jamais par la date de transaction.
"""
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import telecharger_sources as t  # noqa: E402
from ig import chemin  # noqa: E402

BASE = chemin("donnees", "brut")
T7 = "/Volumes/T7 Shield/invest_graphe/donnees_brut/sec_form4_brut"
DOSSIER = chemin("donnees", "brut", "sec_form4_brut")
FORMES = {"3", "4", "5", "3/A", "4/A", "5/A"}
LOT = 500
FILS = 12                # requêtes simultanées (latence SEC 1-3 s) ; débit global plafonné par Cadence
DEBIT = 8.0              # requêtes / s, sous la limite de 10 de la SEC


class Cadence:
    """Plafond global de requêtes par seconde, partagé entre les fils."""
    def __init__(self, debit):
        self.pas, self.suivant, self.verrou = 1.0 / debit, time.monotonic(), threading.Lock()

    def attendre(self):
        with self.verrou:
            t = max(self.suivant, time.monotonic())
            self.suivant = t + self.pas
        time.sleep(max(0.0, t - time.monotonic()))


CADENCE = Cadence(DEBIT)


def preparer_dossier():
    if not os.path.isdir("/Volumes/T7 Shield"):
        raise SystemExit("disque T7 non monté")
    os.makedirs(T7, exist_ok=True)
    if not os.path.lexists(DOSSIER):
        os.symlink(T7, DOSSIER)


def index_trimestre(a, q, ciks):
    """Dépôts de l'univers du trimestre, un par fichier (un dépôt indexé sous l'émetteur ET sous le déclarant, tous
    deux dans l'univers, n'est gardé qu'une fois)."""
    r = t.S.get("https://www.sec.gov/Archives/edgar/full-index/%d/QTR%d/master.idx" % (a, q), timeout=120)
    r.raise_for_status()
    out = {}
    for ligne in r.text.splitlines():
        p = ligne.split("|")
        if len(p) != 5 or not p[0].isdigit():
            continue
        if p[2] in FORMES and int(p[0]) in ciks:
            out.setdefault(p[4], (int(p[0]), p[2], p[3], p[4]))
    time.sleep(0.3)
    return sorted(out.values(), key=lambda x: x[3])


def telecharger(fichier):
    """Un dépôt complet ; nouveaux essais sur coupure réseau, 429 et 5xx. None si échec définitif."""
    for essai in range(5):
        CADENCE.attendre()
        try:
            r = t.S.get("https://www.sec.gov/Archives/" + fichier, timeout=60)
        except Exception as e:  # pragma: no cover - réseau
            print("  %s : %s, nouvel essai" % (fichier, type(e).__name__), flush=True)
            time.sleep(5 * (essai + 1))
            continue
        if r.status_code == 200:
            return r.content
        if r.status_code == 429:
            time.sleep(600)
        elif r.status_code >= 500:
            time.sleep(10 * (essai + 1))
        else:
            return None
    return None


def deja_faits(a, q):
    """Noms des dépôts présents dans les lots COMPLETS du trimestre ; les lots interrompus (.part) sont effacés."""
    deja = set()
    for f in sorted(os.listdir(DOSSIER)):
        if not f.startswith("%dq%d_" % (a, q)):
            continue
        g = os.path.join(DOSSIER, f)
        if f.endswith(".part"):
            os.remove(g)
            continue
        if f.endswith(".zip"):
            with zipfile.ZipFile(g) as z:
                deja |= set(z.namelist())
    return deja


def main(debut=2003, fin=2005):
    preparer_dossier()
    from requests.adapters import HTTPAdapter
    t.S.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=FILS + 4))   # défaut 10 < FILS
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    ciks = set(u["cik"].dropna().astype(int))
    print("%d CIK (%d symboles sans CIK écartés)" % (len(ciks), u["cik"].isna().sum()), flush=True)
    for a in range(debut, fin + 1):
        for q in range(1, 5):
            lignes = index_trimestre(a, q, ciks)
            pd.DataFrame(lignes, columns=["cik", "forme", "depot", "fichier"]).to_csv(
                os.path.join(DOSSIER, "%dq%d_index.csv" % (a, q)), index=False)
            deja = deja_faits(a, q)
            a_faire = [x for x in lignes if os.path.basename(x[3]) not in deja]
            print("%dq%d : %d dépôts de l'univers, %d à télécharger" % (a, q, len(lignes), len(a_faire)), flush=True)
            n_ok = n_err = 0
            lot = len([f for f in os.listdir(DOSSIER) if f.startswith("%dq%d_" % (a, q)) and f.endswith(".zip")])
            for i0 in range(0, len(a_faire), LOT):
                fz = os.path.join(DOSSIER, "%dq%d_%03d.zip" % (a, q, lot))
                bloc = [x[3] for x in a_faire[i0:i0 + LOT]]
                with ThreadPoolExecutor(FILS) as ex:
                    contenus = list(ex.map(telecharger, bloc))       # écriture du zip dans le fil principal seulement
                with zipfile.ZipFile(fz + ".part", "w", compression=zipfile.ZIP_DEFLATED) as z:
                    for fichier, c in zip(bloc, contenus):
                        if c is None:
                            n_err += 1
                        else:
                            z.writestr(os.path.basename(fichier), c)
                            n_ok += 1
                os.replace(fz + ".part", fz)      # lot complet seulement : une coupure ne perd que le lot en cours
                lot += 1
                print("  %d/%d" % (min(i0 + LOT, len(a_faire)), len(a_faire)), flush=True)
            if a_faire:
                t.journal(BASE, {"url": "https://www.sec.gov/Archives/edgar/full-index/%d/QTR%d/master.idx" % (a, q),
                                 "fichier": "sec_form4_brut/%dq%d_*.zip" % (a, q), "elements": n_ok, "echecs": n_err,
                                 "taille": sum(os.path.getsize(os.path.join(DOSSIER, f)) for f in os.listdir(DOSSIER)
                                               if f.startswith("%dq%d_" % (a, q))),
                                 "origine": "EDGAR, formulaires 3/4/5 bruts des sociétés de l'univers ; "
                                            "accord utilisateur 08/12/2026",
                                 "usage": "dirigeants communs et achats d'initiés avant 2006 (plan/10 E1) ; lecture à "
                                          "écrire ; dater par la date de dépôt (%dq%d_index.csv)" % (a, q)})
            print("%dq%d : %d ok, %d échecs" % (a, q, n_ok, n_err), flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
