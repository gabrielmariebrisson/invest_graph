"""Carte compressée du code d'invest_graphe pour les sous-agents (idée AgentMBST code_analyzer.py, avec `ast` standard).

Une ligne par fonction ou classe : `fichier:ligne  nom(arguments)  — 1re ligne de la docstring`. Les agents lisent la
carte, puis seulement les fonctions utiles, au lieu de fichiers entiers (économie de tokens).
Usage : .venv/bin/python scripts/carte_code.py [dossier ou fichier ...]   (défaut : ig scripts)
        .venv/bin/python scripts/carte_code.py ig --motif etat            (filtre sur le nom)
"""
import ast
import os
import sys


def lignes(chemin):
    try:
        arbre = ast.parse(open(chemin, encoding="utf-8").read())
    except (SyntaxError, UnicodeDecodeError) as e:
        return ["%s  (illisible : %s)" % (chemin, e.__class__.__name__)]
    out = []
    for n in ast.walk(arbre):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            args = "" if isinstance(n, ast.ClassDef) else ", ".join(a.arg for a in n.args.args)
            doc = (ast.get_docstring(n) or "").strip().split("\n")[0][:110]
            out.append((n.lineno, "%s:%d  %s(%s)%s" % (chemin, n.lineno, n.name, args, "  — " + doc if doc else "")))
    return [t for _, t in sorted(out)]


def main():
    motif = None
    args = sys.argv[1:]
    if "--motif" in args:
        i = args.index("--motif")
        motif = args[i + 1].lower()
        args = args[:i] + args[i + 2:]
    cibles = args or ["ig", "scripts"]
    for c in cibles:
        fichiers = [c] if c.endswith(".py") else sorted(
            os.path.join(r, f) for r, _, fs in os.walk(c) for f in fs if f.endswith(".py") and "__pycache__" not in r)
        for f in fichiers:
            for ligne in lignes(f):
                if motif is None or motif in ligne.split("  ")[1].lower():
                    print(ligne)


if __name__ == "__main__":
    main()
