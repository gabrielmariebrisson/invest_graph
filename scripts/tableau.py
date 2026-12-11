"""Lecture / archivage du tableau partagé des agents (mémoire de travail commune, niveau 2).

  python scripts/tableau.py lire [--agent nom] [--n 5]   → derniers rapports de la tâche en cours, résumés
  python scripts/tableau.py archiver                     → déplace le tableau dans resultats/verification/tableaux/
                                                           (à la fin d'une tâche : TERMINE ou ABANDON)
"""
import json
import os
import shutil
import sys
from datetime import datetime

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIF = os.environ.get("IG_VERIF_DIR") or os.path.join(RACINE, "resultats", "verification")
T = os.path.join(VERIF, "tableau_partage.jsonl")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "lire"
    if cmd == "archiver":
        if os.path.exists(T):
            d = os.path.join(os.path.dirname(T), "tableaux")
            os.makedirs(d, exist_ok=True)
            shutil.move(T, os.path.join(d, datetime.now().strftime("%Y%m%d_%H%M%S") + ".jsonl"))
            print("tableau archivé")
        return
    args = sys.argv[2:]
    agent = args[args.index("--agent") + 1] if "--agent" in args else None
    n = int(args[args.index("--n") + 1]) if "--n" in args else 5
    if not os.path.exists(T):
        print("tableau vide (aucun rapport pour la tâche en cours)")
        return
    lignes = [json.loads(x) for x in open(T, encoding="utf-8") if x.strip()]
    if agent:
        lignes = [x for x in lignes if x["agent"] == agent]
    for x in lignes[-n:]:
        print("## %s (v%s, %s, contrat %s)\n%s\n" % (x["agent"], x["version"], x["quand"], x["contrat"], x["rapport"]))


if __name__ == "__main__":
    main()
