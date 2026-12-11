"""Phase B accélérée de telecharger_8k.py : textes des 8-K téléchargés en parallèle, au plus près de la limite de la
SEC (10 requêtes par seconde : on plafonne à 9,5 pour toutes les requêtes réunies, via un seau à jetons partagé).
Ordre : 2010-2022 (entraînement + validation) d'abord, puis 2023 et après, puis avant 2010. Reprise possible : les
fichiers déjà écrits sont sautés. Même format de sortie que telecharger_8k.py.
"""
import gzip
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from telecharger_8k import DEST, texte  # noqa: E402

CFG = charger_config()
DEBIT = 9.5            # requêtes par seconde, toutes connexions réunies (limite SEC : 10)
FILS = 16              # connexions simultanées (la latence d'environ 1 s par requête impose le parallélisme)


class Seau:
    def __init__(self, debit):
        self.intervalle = 1.0 / debit
        self.prochain = time.monotonic()
        self.verrou = threading.Lock()

    def attendre(self):
        with self.verrou:
            t = max(self.prochain, time.monotonic())
            self.prochain = t + self.intervalle
        time.sleep(max(0.0, t - time.monotonic()))


SEAU = Seau(DEBIT)
LOCAL = threading.local()
REFUS = {"n": 0}


def session():
    if not hasattr(LOCAL, "s"):
        LOCAL.s = requests.Session()
        LOCAL.s.headers["User-Agent"] = CFG["donnees"]["user_agent_sec"]
    return LOCAL.s


def obtenir(url):
    for essai in range(5):
        SEAU.attendre()
        try:
            r = session().get(url, timeout=60)
        except requests.RequestException:
            time.sleep(3 * (essai + 1))
            continue
        if r.status_code in (403, 429, 503):        # la SEC freine : on ralentit tout le monde
            REFUS["n"] += 1
            with SEAU.verrou:
                SEAU.prochain = time.monotonic() + 10 * (essai + 1)
            continue
        return r
    return None


def un_depot(r):
    dossier = os.path.join(DEST, str(r.cik))
    f = os.path.join(dossier, r.acc + ".txt.gz")
    if os.path.exists(f):
        return 0
    acc = r.acc.replace("-", "")
    base = "https://www.sec.gov/Archives/edgar/data/%d/%s/" % (r.cik, acc)
    docs = []
    ix = obtenir(base + "index.json")
    if ix is not None and ix.status_code == 200:
        try:
            docs = [it["name"] for it in ix.json().get("directory", {}).get("item", [])]
        except ValueError:
            docs = []
    voulus = [r.doc] if isinstance(r.doc, str) and r.doc else []
    voulus += [d for d in docs if re.search(r"ex-?99", d, re.I) and d.endswith((".htm", ".html", ".txt"))]
    if not voulus and docs:        # document principal inconnu dans l'index : premier .htm / .txt du dépôt
        voulus = [d for d in docs if d.endswith((".htm", ".txt")) and "index" not in d][:1]
    morceaux = []
    for nom in dict.fromkeys(voulus):
        rr = obtenir(base + nom)
        if rr is not None and rr.status_code == 200:
            morceaux.append("=== %s ===\n%s" % (nom, texte(rr.text)))
    if not morceaux:
        return 0
    os.makedirs(dossier, exist_ok=True)
    tmp = f + ".part"
    with gzip.open(tmp, "wt", encoding="utf-8") as g:
        g.write("cik=%d acc=%s date=%s acceptation=%s items=%s\n" % (r.cik, r.acc, r.date, r.acceptation, r.items))
        g.write("\n".join(morceaux))
    os.replace(tmp, f)                # écriture atomique : jamais de fichier à moitié écrit
    return 1


def main():
    df = pd.read_parquet(chemin("donnees", "derive", "huit_k_index.parquet"))
    df["d"] = pd.to_datetime(df["date"])
    df["fait"] = [os.path.exists(os.path.join(DEST, str(c), a + ".txt.gz")) for c, a in zip(df["cik"], df["acc"])]
    df = df[~df["fait"]]
    prio = (df["d"] >= "2010-01-01") & (df["d"] <= "2022-12-31")
    apres = df["d"] > "2022-12-31"
    df = pd.concat([df[prio].sort_values("d"), df[apres].sort_values("d"), df[~prio & ~apres].sort_values("d")])
    print("restant : %d (2010-2022 : %d, après 2022 : %d, avant 2010 : %d) ; %d connexions, %.1f requêtes/s" % (
        len(df), prio.sum(), apres.sum(), (~prio & ~apres).sum(), FILS, DEBIT), flush=True)
    t0, fait, vus = time.time(), 0, 0
    with ThreadPoolExecutor(FILS) as ex:
        # soumission par paquets pour garder l'ordre de priorité et une mémoire bornée
        lignes = list(df.itertuples())
        for k in range(0, len(lignes), 2000):
            futs = [ex.submit(un_depot, r) for r in lignes[k:k + 2000]]
            for fu in as_completed(futs):
                vus += 1
                try:
                    fait += fu.result()
                except Exception as e:          # un dépôt en erreur ne doit pas arrêter le reste
                    print("  erreur :", repr(e)[:200], flush=True)
            dt = time.time() - t0
            print("  %d / %d traités, %d écrits, %.2f dépôts/s, refus SEC %d, reste ~%.1f h" % (
                vus, len(lignes), fait, vus / dt, REFUS["n"], (len(lignes) - vus) / max(vus / dt, 1e-6) / 3600),
                flush=True)
    print("terminé en %.1f h" % ((time.time() - t0) / 3600), flush=True)


if __name__ == "__main__":
    main()
