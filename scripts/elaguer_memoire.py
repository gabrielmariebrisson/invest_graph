"""Élagage de la mémoire du système multi-agent (état de l'art : mémoire élaguée, entrées périmées retirées, sinon
elles reviennent polluer le contexte). Rapport seulement, sauf --nettoyer (vieux tableaux archivés uniquement).

Vérifie :
  1. catalogue_erreurs.md : chaque `fichier.py` / `module.fonction` / `fonction()` cité existe encore (sinon PÉRIMÉ) ;
     motifs en double (même 1re colonne normalisée) ;
  2. mémoire Claude du projet : fichiers cités par MEMORY.md présents, fichiers présents indexés, taille de l'index ;
  3. tableaux archivés de plus de 30 jours (supprimés avec --nettoyer).
Usage : .venv/bin/python scripts/elaguer_memoire.py [--nettoyer]   (code 1 si quelque chose est à élaguer)
"""
import ast
import os
import re
import sys
import time
import unicodedata

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIF = os.environ.get("IG_VERIF_DIR") or os.path.join(RACINE, "resultats", "verification")
CATALOGUE = os.path.join(RACINE, "resultats", "verification", "catalogue_erreurs.md")
MEMOIRE = os.path.expanduser("~/.claude/projects/-Users-gabrielmariebrisson-Documents-invest-graphe/memory")
TABLEAUX = os.path.join(VERIF, "tableaux")


def symboles():
    """Noms de toutes les fonctions et classes de ig/ et scripts/ (module ast, sans exécuter le code)."""
    noms = set()
    for d in ("ig", "scripts"):
        for r, _, fs in os.walk(os.path.join(RACINE, d)):
            for f in fs:
                if f.endswith(".py"):
                    try:
                        t = ast.parse(open(os.path.join(r, f), encoding="utf-8").read())
                    except (SyntaxError, UnicodeDecodeError):
                        continue
                    noms |= {n.name for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                    noms |= {x.id for n in ast.walk(t) if isinstance(n, ast.Assign) for x in n.targets
                             if isinstance(x, ast.Name)}
    return noms


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def catalogue(noms):
    pb = []
    if not os.path.exists(CATALOGUE):
        return ["catalogue absent"]
    vus = {}
    for i, l in enumerate(open(CATALOGUE, encoding="utf-8"), 1):
        if not l.startswith("|") or l.startswith("|---") or "Motif |" in l:
            continue
        cellules = [c.strip() for c in l.strip().strip("|").split("|")]
        cle = norm(cellules[0])[:60]
        if cle in vus:
            pb.append("ligne %d : motif en double avec la ligne %d (« %s »)" % (i, vus[cle], cellules[0][:50]))
        vus[cle] = i
        for f in re.findall(r"`([\w/.-]+\.py)", l):
            chemins = [os.path.join(RACINE, f), os.path.join(RACINE, "scripts", f), os.path.join(RACINE, "ig", f),
                       os.path.join(RACINE, "ig", "donnees", f)]
            if not any(os.path.exists(c) for c in chemins):
                pb.append("ligne %d : fichier cité introuvable : %s (PÉRIMÉ ?)" % (i, f))
        for mod, fn in re.findall(r"`?(\w+)\.(\w+)`?", l):
            if mod in ("en_main", "noeuds_annexes", "sec", "panneau", "periodes", "fino1_clients_texte",
                       "controles_apres_reconstruction", "scoreur", "ppo") and fn not in ("py",) and fn not in noms:
                pb.append("ligne %d : %s.%s n'existe plus (PÉRIMÉ ?)" % (i, mod, fn))
    return pb


def memoire():
    pb = []
    idx = os.path.join(MEMOIRE, "MEMORY.md")
    if not os.path.exists(idx):
        return ["index MEMORY.md absent"]
    texte = open(idx, encoding="utf-8").read()
    cites = set(re.findall(r"\]\(([^)]+\.md)\)", texte))
    presents = {f for f in os.listdir(MEMOIRE) if f.endswith(".md") and f != "MEMORY.md"}
    pb += ["MEMORY.md cite un fichier absent : %s" % f for f in sorted(cites - presents)]
    pb += ["mémoire non indexée dans MEMORY.md : %s" % f for f in sorted(presents - cites)]
    n = len([l for l in texte.splitlines() if l.strip()])
    if n > 40:
        pb.append("MEMORY.md a %d entrées (> 40) : fusionner les mémoires voisines" % n)
    return pb


def tableaux(nettoyer):
    pb = []
    if os.path.isdir(TABLEAUX):
        vieux = [f for f in os.listdir(TABLEAUX) if time.time() - os.path.getmtime(os.path.join(TABLEAUX, f)) > 30 * 86400]
        if vieux:
            if nettoyer:
                for f in vieux:
                    os.remove(os.path.join(TABLEAUX, f))
                print("%d tableaux archivés de plus de 30 jours supprimés" % len(vieux))
            else:
                pb.append("%d tableaux archivés de plus de 30 jours (--nettoyer pour les supprimer)" % len(vieux))
    return pb


def main():
    pb = catalogue(symboles()) + memoire() + tableaux("--nettoyer" in sys.argv)
    for p in pb:
        print("À ÉLAGUER : " + p)
    if not pb:
        print("mémoire propre (catalogue, mémoire Claude, tableaux)")
    sys.exit(1 if pb else 0)


if __name__ == "__main__":
    main()
