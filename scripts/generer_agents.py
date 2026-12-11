"""Génère .claude/agents/*.md depuis le registre unique (.claude/registre.yaml) et les sources (.claude/src/).

Structure reprise d'AgentMBST (config centrale + gabarit) : une seule source par réglage. Chaque agent =
en-tête (nom, description, modèle, outils, tirés du registre) + corps propre (src/<agent>.md) + blocs optionnels
(src/_bloc_<nom>.md, listés dans le registre) + règles communes (src/_commun.md) + contrat de réponse.
Usage : .venv/bin/python scripts/generer_agents.py            (écrit les fichiers)
        .venv/bin/python scripts/generer_agents.py --reveiller nom  (agent en sommeil → actif, puis génère)
        .venv/bin/python scripts/generer_agents.py --endormir nom   (agent actif → sommeil, puis génère)
        .venv/bin/python scripts/generer_agents.py --verifier (code 1 si un fichier généré n'est pas à jour)
"""
import os
import sys

import yaml

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CL = os.path.join(RACINE, ".claude")


def lire(*p):
    return open(os.path.join(CL, *p), encoding="utf-8").read().strip()


def registre():
    return yaml.safe_load(open(os.path.join(CL, "registre.yaml"), encoding="utf-8"))


def contrat_texte(c):
    t = "Contrat de réponse (vérifié automatiquement avant remise) : au plus %d lignes" % c["max_lignes"]
    if c.get("premiere_ligne"):
        t += " ; 1re ligne conforme à `%s`" % c["premiere_ligne"]
    for rx in c.get("doit_contenir", []):
        t += " ; doit contenir `%s`" % rx
    return t + "."


def generer(nom, a):
    blocs = "\n\n".join(lire("src", "_bloc_%s.md" % b) for b in a.get("blocs", []))
    corps = [lire("src", nom + ".md")]
    if blocs:
        corps.append(blocs)
    corps += [contrat_texte(a["contrat"]), lire("src", "_commun.md")]
    entete = yaml.safe_dump({"name": nom, "description": a["description"], "model": a["modele"],
                             "tools": ", ".join(a["outils"])}, allow_unicode=True, sort_keys=False, width=10000)
    return ("---\n%s---\n<!-- GÉNÉRÉ par scripts/generer_agents.py depuis .claude/registre.yaml (version %d) et "
            ".claude/src/%s.md : ne pas éditer ce fichier -->\n\n%s\n") % (entete, a["version"], nom, "\n\n".join(corps))


def deplacer(nom, vers_actif, raison=""):
    """Réveille ou endort un agent : entrée du registre ET fichier source (src/ ↔ src/_sommeil/)."""
    import shutil
    p = os.path.join(CL, "registre.yaml")
    tete = "".join(l for l in open(p, encoding="utf-8") if l.startswith("#"))
    r = yaml.safe_load(open(p, encoding="utf-8"))
    de, vers = ("sommeil", "agents") if vers_actif else ("agents", "sommeil")
    if nom not in r.get(de, {}):
        sys.exit("%s n'est pas dans la section « %s » du registre" % (nom, de))
    a = r[de].pop(nom)
    if vers_actif:
        a.pop("sommeil", None)
    else:
        a["sommeil"] = raison or "mis en sommeil"
    r.setdefault(vers, {})[nom] = a
    src, dormant = os.path.join(CL, "src", nom + ".md"), os.path.join(CL, "src", "_sommeil", nom + ".md")
    os.makedirs(os.path.dirname(dormant), exist_ok=True)
    shutil.move(dormant, src) if vers_actif else shutil.move(src, dormant)
    if not vers_actif and os.path.exists(os.path.join(CL, "agents", nom + ".md")):
        os.remove(os.path.join(CL, "agents", nom + ".md"))
    open(p, "w", encoding="utf-8").write(tete + yaml.safe_dump(r, allow_unicode=True, sort_keys=False, width=120))
    print("%s %s" % (nom, "réveillé" if vers_actif else "mis en sommeil"))


def main():
    if "--reveiller" in sys.argv or "--endormir" in sys.argv:
        cle = "--reveiller" if "--reveiller" in sys.argv else "--endormir"
        i = sys.argv.index(cle)
        deplacer(sys.argv[i + 1], cle == "--reveiller", " ".join(sys.argv[i + 2:]))
    r = registre()
    verifier = "--verifier" in sys.argv
    perimes = []
    for nom, a in r["agents"].items():
        txt = generer(nom, a)
        f = os.path.join(CL, "agents", nom + ".md")
        actuel = open(f, encoding="utf-8").read() if os.path.exists(f) else None
        if actuel != txt:
            perimes.append(nom)
            if not verifier:
                open(f, "w", encoding="utf-8").write(txt)
    orphelins = sorted(set(x[:-3] for x in os.listdir(os.path.join(CL, "agents")) if x.endswith(".md"))
                       - set(r["agents"]))
    if verifier:
        if perimes or orphelins:
            print("agents à régénérer : %s ; hors registre : %s" % (perimes, orphelins))
            sys.exit(1)
        print("agents à jour (%d)" % len(r["agents"]))
    else:
        print("%d agents générés, %d modifiés %s ; hors registre : %s" % (len(r["agents"]), len(perimes), perimes,
                                                                          orphelins))


if __name__ == "__main__":
    main()
