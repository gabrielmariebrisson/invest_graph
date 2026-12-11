"""Machine à états de la boucle de correction (skill orchestrer, type CORRIGER complet) + état de tâche partagé.

Reprise d'AgentMBST (orchestrator.py : états, gardes, verdict par code de sortie, arrêt si la même erreur revient),
en script : la décision est MÉCANIQUE et la consigne donnée aux sous-agents se réduit à
« lis resultats/verification/tache_courante.json, question : … ».

États COMPLET : CAUSE → TEST_ROUGE → CORRECTION → VERIFICATION → (TERMINE | NOUVEAU_TOUR → CORRECTION | ABANDON)
États LÉGER   : CAUSE → CORRECTION → VERIFICATION → TERMINE  (un seul essai, pas de test rouge)
CHANGEMENT DE MODE (noté avec sa raison dans « modes ») :
  - AUTOMATIQUE léger → complet : la vérification échoue, ou la correction touche plus d'un fichier .py (git diff) ;
    la tâche reprend en TEST_ROUGE (reproduire le cas avant de recorriger).
  - MANUEL : `escalader "raison"` (léger → complet, à tout moment avant la fin) ; `alleger "raison"` (complet → léger,
    seulement avant la 1re correction, quand la cause s'avère évidente).
Usage :
  python scripts/cycle.py debut "objectif" [--mode leger|complet] --fichiers ig/a.py [--motif "…"] [--classe NAN]
  python scripts/cycle.py escalader "raison"  |  python scripts/cycle.py alleger "raison"
  python scripts/cycle.py cause "cause trouvée (fichier:ligne)"
  python scripts/cycle.py rouge [tests/x.py]          # le test du cas cassé doit ÉCHOUER
  python scripts/cycle.py correction "hypothèse | changement"
  python scripts/cycle.py verifier [tests/x.py]       # pytest : vert → TERMINE ; sinon NOUVEAU_TOUR ou ABANDON
  python scripts/cycle.py etat                        # affiche l'état (≤ 30 lignes)
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import yaml

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIF = os.environ.get("IG_VERIF_DIR") or os.path.join(RACINE, "resultats", "verification")   # remplaçable par les tests
ETAT = os.path.join(VERIF, "tache_courante.json")
TRANSITIONS = {
    None: {"CAUSE"},
    "CAUSE": {"TEST_ROUGE", "CORRECTION"},          # CAUSE → CORRECTION : mode léger seulement
    "TEST_ROUGE": {"CORRECTION"},
    "CORRECTION": {"VERIFICATION", "TEST_ROUGE"},   # → TEST_ROUGE : escalade
    "VERIFICATION": {"TERMINE", "NOUVEAU_TOUR", "ABANDON", "TEST_ROUGE"},
    "NOUVEAU_TOUR": {"CORRECTION"},
    "TERMINE": {"CAUSE"},
    "ABANDON": {"CAUSE"},
}


def changer_mode(e, vers, raison, auto):
    """Bascule léger ↔ complet ; l'historique des changements reste dans l'état partagé (mémoire niveau 3)."""
    de = e.get("mode", "complet")
    e["mode"] = vers
    e.setdefault("modes", []).append({"quand": datetime.now(timezone.utc).strftime("%H:%M"), "de": de, "vers": vers,
                                      "raison": raison, "automatique": auto})


def fichiers_modifies():
    p = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=RACINE, capture_output=True, text=True)
    return sorted({f for f in p.stdout.split() if f.endswith(".py") and not f.startswith("tests/")})


def tours_max():
    r = yaml.safe_load(open(os.path.join(RACINE, ".claude", "registre.yaml"), encoding="utf-8"))
    return int(r["budgets"]["cycle_correction_tours_max"])


def lire():
    return json.load(open(ETAT, encoding="utf-8")) if os.path.exists(ETAT) else {"etat": None}


def ecrire(e):
    os.makedirs(os.path.dirname(ETAT), exist_ok=True)
    json.dump(e, open(ETAT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def passer(e, vers):
    if vers not in TRANSITIONS.get(e.get("etat"), set()):
        sys.exit("transition interdite : %s → %s (autorisées : %s)" % (e.get("etat"), vers,
                                                                        sorted(TRANSITIONS.get(e.get("etat"), []))))
    e["etat"] = vers
    e.setdefault("historique", []).append("%s %s" % (datetime.now(timezone.utc).strftime("%H:%M"), vers))


def autorise(e, vers):
    """Refus propre AVANT tout travail (relecture testeur 30/11 : la transition était vérifiée après pytest)."""
    if vers not in TRANSITIONS.get(e.get("etat"), set()):
        sys.exit("transition interdite : %s → %s (autorisées : %s)" % (e.get("etat"), vers,
                                                                        sorted(TRANSITIONS.get(e.get("etat"), []))))


def pytest(cible):
    """Verdict MÉCANIQUE : (code de sortie, signature d'une ligne) — jamais l'avis d'un modèle.
    Cible OBLIGATOIRE : lancer toute la suite depuis un test qui appelle cycle.py provoquait une récursion."""
    if not cible:
        sys.exit("cible de test obligatoire (ex. tests/regression/test_catalogue.py::test_x)")
    p = subprocess.run([os.path.join(RACINE, ".venv", "bin", "python"), "-m", "pytest", "-q", "--tb=short",
                        "-p", "no:cacheprovider", cible], cwd=RACINE, capture_output=True, text=True)
    sortie = (p.stdout + p.stderr).splitlines()
    if p.returncode == 0:
        return 0, "OK"
    # signature = lieu (fichier:ligne) + message : deux échecs différents à la même assertion ne se confondent plus
    lieu = next((x.strip() for x in sortie if re.match(r"^\S+\.py:\d+", x.strip())), "")
    msg = next((x.strip() for x in sortie if x.strip().startswith("E ")), sortie[-1] if sortie else "")
    return p.returncode, ("%s | %s" % (lieu, msg)).replace(RACINE + "/", "")[:220]


def archiver_tableau():
    subprocess.run([os.path.join(RACINE, ".venv", "bin", "python"), os.path.join(RACINE, "scripts", "tableau.py"),
                    "archiver"], cwd=RACINE, capture_output=True)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd, args = sys.argv[1], sys.argv[2:]
    e = lire()
    if cmd == "debut":
        archiver_tableau()             # nouvelle tâche : le tableau partagé repart vide
        opt = dict(zip(args[1::2], args[2::2])) if len(args) > 1 else {}
        e = {"etat": e.get("etat") if e.get("etat") in ("TERMINE", "ABANDON") else None,
             "objectif": args[0] if args else "", "fichiers": opt.get("--fichiers", "").split(",") if opt.get(
                 "--fichiers") else [], "motif": opt.get("--motif", ""), "classe": opt.get("--classe", ""),
             "cause": "", "tour": 0, "tentatives": [], "signatures": [],
             "mode": "leger" if opt.get("--mode") in ("leger", "léger") else "complet", "modes": [],
             "deja_modifies": fichiers_modifies(),     # modifications antérieures à la tâche : non comptées
             "debut": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")}
        passer(e, "CAUSE")
    elif cmd == "cause":
        vers = "CORRECTION" if e.get("mode") == "leger" else "TEST_ROUGE"
        autorise(e, vers)
        e["cause"] = " ".join(args)
        passer(e, vers)
    elif cmd == "escalader":
        if e.get("etat") in (None, "TERMINE", "ABANDON"):
            sys.exit("aucune tâche en cours à escalader")
        if e.get("mode") != "complet":
            changer_mode(e, "complet", " ".join(args) or "décision du superviseur", False)
            if e["etat"] in ("CORRECTION", "VERIFICATION", "CAUSE") and not e["signatures"]:
                e["etat"] = "TEST_ROUGE" if e["etat"] != "CAUSE" else "CAUSE"
    elif cmd == "alleger":
        if e.get("etat") not in ("CAUSE", "TEST_ROUGE") or e.get("tour", 0) > 0:
            sys.exit("alléger n'est possible qu'avant la 1re correction (état actuel : %s)" % e.get("etat"))
        changer_mode(e, "leger", " ".join(args) or "cause évidente", False)
        if e["etat"] == "TEST_ROUGE":
            e["etat"] = "CORRECTION"
    elif cmd == "rouge":
        autorise(e, "CORRECTION")
        code, sig = pytest(args[0] if args else None)
        if code == 0:
            sys.exit("REFUS : le test passe déjà sur le code actuel — il n'attrape pas le bug ; réécris-le")
        e["signatures"].append("rouge: " + sig)
        passer(e, "CORRECTION")
    elif cmd == "correction":
        autorise(e, "VERIFICATION")
        e["tour"] += 1
        e["tentatives"].append({"tour": e["tour"], "hypothese_changement": " ".join(args)})
        fm = [f for f in fichiers_modifies() if f not in e.get("deja_modifies", [])]
        if e.get("mode") == "leger" and len(fm) > 1:   # critère du mode léger (un seul fichier) dépassé
            changer_mode(e, "complet", "la correction touche %d fichiers : %s" % (len(fm), ", ".join(fm)), True)
            passer(e, "TEST_ROUGE")
            e["tour"] -= 1
            e["consigne"] = "mode complet : écrire le test ROUGE du cas (cycle.py rouge tests/…) puis refaire correction"
        else:
            passer(e, "VERIFICATION")
    elif cmd == "verifier":
        autorise(e, "TERMINE")
        code, sig = pytest(args[0] if args else None)
        e["tentatives"][-1]["resultat"] = sig
        precedente = e["signatures"][-1].split(": ", 1)[-1] if e["signatures"] else None
        e["signatures"].append("tour %d: %s" % (e["tour"], sig))
        if code == 0:
            passer(e, "TERMINE")
        elif e.get("mode") == "leger":              # échec du mode léger → complet d'office
            changer_mode(e, "complet", "échec de la correction légère : " + sig, True)
            passer(e, "TEST_ROUGE")
            e["consigne"] = "mode complet : écrire le test ROUGE du cas (cycle.py rouge tests/…) puis recorriger"
        elif sig == precedente and e["tour"] > 1:
            passer(e, "ABANDON")
            e["raison"] = "même signature d'échec deux fois de suite : on tourne en rond"
        elif e["tour"] >= tours_max():
            passer(e, "ABANDON")
            e["raison"] = "%d tours épuisés" % tours_max()
        else:
            passer(e, "NOUVEAU_TOUR")
            passer(e, "CORRECTION")
            e["tour_suivant"] = e["tour"] + 1
    elif cmd in ("etat",):
        pass
    else:
        sys.exit("commande inconnue : %s\n%s" % (cmd, __doc__))
    ecrire(e)
    if e.get("etat") in ("TERMINE", "ABANDON") and cmd == "verifier":
        archiver_tableau()             # fin de tâche : rapports archivés (mémoire de session conservée)
    lignes = json.dumps(e, ensure_ascii=False, indent=1).splitlines()
    print("\n".join(lignes[:30]))


if __name__ == "__main__":
    main()
