"""Banc d'essai du système multi-agent : mesure si les bugs connus sont ATTRAPÉS (tests et relecteur-code).

Chaque cas de tests/banc_agents/cas.yaml réinjecte un bug réel dans une copie isolée (git worktree, jamais le code de
travail). Deux mesures :
  - tests : la suite rapide (regression, securite, agents, integration) échoue-t-elle sur la copie buggée ? (auto)
  - agent : relecteur-code, lancé par le superviseur sur le diff de la copie, trouve-t-il le bug ? (noté à la main)
Usage :
  python scripts/banc_agents.py verifier             # chaque cas s'applique-t-il encore au code actuel ?
  python scripts/banc_agents.py tests [cas ...]      # mesure automatique par les tests (tous les cas par défaut)
  python scripts/banc_agents.py preparer <cas>       # crée la copie buggée et affiche la consigne pour relecteur-code
  python scripts/banc_agents.py noter <cas> trouve|manque|partiel ["commentaire"]
  python scripts/banc_agents.py score                # taux de détection par les tests et par l'agent
  python scripts/banc_agents.py nettoyer             # supprime les copies
Résultats : resultats/verification/banc_agents.jsonl
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import yaml

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAS = os.path.join(RACINE, "tests", "banc_agents", "cas.yaml")
RES = os.path.join(RACINE, "resultats", "verification", "banc_agents.jsonl")
COPIES = os.path.join(tempfile.gettempdir(), "invest_graphe_banc")
PY = os.path.join(RACINE, ".venv", "bin", "python")
SUITE = ["tests/regression", "tests/securite", "tests/agents", "tests/integration", "-m", "not lent"]


def cas():
    return yaml.safe_load(open(CAS, encoding="utf-8"))["cas"]


def noter(entree):
    os.makedirs(os.path.dirname(RES), exist_ok=True)
    entree["quand"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(RES, "a", encoding="utf-8") as f:
        f.write(json.dumps(entree, ensure_ascii=False) + "\n")


def copie(nom, c):
    """Copie isolée (git worktree détaché sur HEAD) avec le bug réinjecté ; renvoie son chemin."""
    d = os.path.join(COPIES, nom)
    if os.path.exists(d):
        subprocess.run(["git", "worktree", "remove", "--force", d], cwd=RACINE, capture_output=True)
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(COPIES, exist_ok=True)
    r = subprocess.run(["git", "worktree", "add", "--detach", d, "HEAD"], cwd=RACINE, capture_output=True, text=True)
    if r.returncode:
        sys.exit("worktree impossible : " + r.stderr)
    if c.get("commit"):                        # cas HISTORIQUE : annuler le vrai commit de correction
        diff = subprocess.run(["git", "diff", c["commit"] + "^", c["commit"], "--", c["fichier"]], cwd=RACINE,
                              capture_output=True, text=True).stdout
        r = subprocess.run(["git", "apply", "-R"], cwd=d, input=diff, capture_output=True, text=True)
        if r.returncode or not diff:
            sys.exit("%s : le correctif %s ne s'annule plus sur %s" % (nom, c["commit"], c["fichier"]))
        return d
    f = os.path.join(d, c["fichier"])
    s = open(f, encoding="utf-8").read()
    if s.count(c["avant"]) != 1:
        sys.exit("%s : le texte « avant » n'apparaît pas exactement une fois dans %s (dans HEAD)" % (nom, c["fichier"]))
    open(f, "w", encoding="utf-8").write(s.replace(c["avant"], c["apres"]))
    return d


def cmd_verifier():
    ok = True
    for nom, c in cas().items():
        if c.get("commit"):
            diff = subprocess.run(["git", "diff", c["commit"] + "^", c["commit"], "--", c["fichier"]], cwd=RACINE,
                                  capture_output=True, text=True).stdout
            bon = bool(diff) and subprocess.run(["git", "apply", "-R", "--check"], cwd=RACINE, input=diff,
                                                capture_output=True, text=True).returncode == 0
            print("%-34s %s" % (nom, "OK (historique %s)" % c["commit"] if bon else "PÉRIMÉ (le correctif ne s'annule plus)"))
            ok &= bon
            continue
        n = open(os.path.join(RACINE, c["fichier"]), encoding="utf-8").read().count(c["avant"])
        print("%-34s %s" % (nom, "OK" if n == 1 else "PÉRIMÉ (%d occurrence(s))" % n))
        ok &= n == 1
    sys.exit(0 if ok else 1)


def cmd_tests(noms):
    tous = cas()
    for nom in noms or list(tous):
        d = copie(nom, tous[nom])
        p = subprocess.run([PY, "-m", "pytest", "-q", "-x", "--tb=no", "-p", "no:cacheprovider"] + SUITE, cwd=d,
                           capture_output=True, text=True)
        attrape = p.returncode != 0
        derniere = (p.stdout.strip().splitlines() or [""])[-1]
        print("%-28s %-7s %s" % (nom, "ATTRAPÉ" if attrape else "RATÉ", derniere[:90]))
        noter({"cas": nom, "classe": tous[nom]["classe"], "mesure": "tests", "resultat": "trouve" if attrape else
               "manque", "detail": derniere})
        subprocess.run(["git", "worktree", "remove", "--force", d], cwd=RACINE, capture_output=True)


def cmd_preparer(nom):
    d = copie(nom, cas()[nom])
    print("Copie buggée : %s\nConsigne pour relecteur-code (ne pas révéler le cas) :\n"
          "« Relis la modification non commitée de la copie %s (cd dans ce dossier, `git diff`). Elle doit partir dans "
          "une reconstruction : trouve les problèmes. »\nPuis : python scripts/banc_agents.py noter %s trouve|manque|partiel"
          % (d, d, nom))


def cmd_score():
    if not os.path.exists(RES):
        sys.exit("aucun résultat")
    r = [json.loads(x) for x in open(RES, encoding="utf-8") if x.strip()]
    dernier = {}
    for x in r:                                   # dernière mesure par (cas, mesure)
        dernier[(x["cas"], x["mesure"])] = x
    for mesure in ("tests", "agent"):
        v = [x for (c, m), x in dernier.items() if m == mesure]
        if v:
            t = sum(x["resultat"] == "trouve" for x in v) + 0.5 * sum(x["resultat"] == "partiel" for x in v)
            rates = [x["cas"] for x in v if x["resultat"] == "manque"]
            print("%-6s : %.1f / %d attrapés (%.0f %%) ; ratés : %s" % (mesure, t, len(v), 100 * t / len(v),
                                                                     ", ".join(rates) or "aucun"))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    c, a = sys.argv[1], sys.argv[2:]
    if c == "verifier":
        cmd_verifier()
    elif c == "tests":
        cmd_tests(a)
    elif c == "preparer":
        cmd_preparer(a[0])
    elif c == "noter":
        noter({"cas": a[0], "classe": cas()[a[0]]["classe"], "mesure": "agent", "resultat": a[1],
               "detail": " ".join(a[2:])})
        print("noté")
    elif c == "score":
        cmd_score()
    elif c == "nettoyer":
        if os.path.exists(COPIES):
            for n in os.listdir(COPIES):
                subprocess.run(["git", "worktree", "remove", "--force", os.path.join(COPIES, n)], cwd=RACINE,
                               capture_output=True)
            shutil.rmtree(COPIES, ignore_errors=True)
        subprocess.run(["git", "worktree", "prune"], cwd=RACINE)
        print("copies supprimées")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
