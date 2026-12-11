"""Vérifie le CONTRAT de réponse d'un sous-agent (registre .claude/registre.yaml) — hook PreToolUse sur SubagentHandback.

Idée AgentMBST (schémas de sortie par agent, schema.py), en DUR : AgentMBST journalisait l'échec puis continuait ;
ici, un rapport non conforme est BLOQUÉ (code 2) et l'agent reçoit la raison pour se corriger, UNE fois par agent
(garde anti-boucle) ; à la 2e non-conformité, le rapport passe avec contrat=ko au journal.
Entrée : JSON du hook sur stdin (tool_input.message ; agent_type et agent_id si fournis).
Usage direct : echo '{"agent_type":"verificateur-echantillon","tool_input":{"message":"justes : 5 / 5"}}' | python verifier_contrat.py
"""
import json
import os
import re
import sys
from datetime import datetime, timezone

import yaml

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# IG_VERIF_DIR : dossier de mémoire remplaçable (les TESTS l'isolent ; 30/11 : ils polluaient la vraie mémoire)
VERIF = os.environ.get("IG_VERIF_DIR") or os.path.join(RACINE, "resultats", "verification")
JOURNAL = os.path.join(VERIF, "journal_agents.jsonl")
ESSAIS = os.path.join(VERIF, ".contrats_essais.json")


def controler(message, contrat):
    """Liste des manquements (vide = conforme). Une réponse « QUESTION : … » d'une ligne est toujours conforme."""
    lignes = [x for x in (message or "").strip().splitlines() if x.strip()]
    if len(lignes) == 1 and lignes[0].strip().startswith("QUESTION :"):
        return []
    fautes = []
    if not lignes:
        fautes.append("réponse vide")
        return fautes
    mx = contrat.get("max_lignes")
    utiles = [x for x in lignes if not re.match(r"^\s*confiance\s*:", x, re.I)]
    if mx and len(utiles) > mx:
        fautes.append("%d lignes non vides pour un maximum de %d : résume" % (len(utiles), mx))
    pl = contrat.get("premiere_ligne")
    if pl and not re.search(pl, lignes[0].strip()):
        fautes.append("la 1re ligne doit correspondre à %s" % pl)
    # indice de confiance obligatoire (état de l'art, mémoire « affirmations avec preuves », 30/11/2026)
    if not re.search(r"^\s*confiance\s*:\s*(haute|moyenne|basse)\b", message, re.I | re.M):
        fautes.append("dernière ligne obligatoire : « confiance : haute|moyenne|basse — preuve »")
    for rx in contrat.get("doit_contenir", []):
        if not re.search(rx, message, re.I):
            fautes.append("la réponse doit contenir %s" % rx)
    return fautes


def journal(entree):
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(entree, ensure_ascii=False) + "\n")


TABLEAU = os.path.join(VERIF, "tableau_partage.jsonl")
ETAT_TACHE = os.path.join(VERIF, "tache_courante.json")


def deposer_tableau(agent, version, agent_id, msg, contrat):
    """Mémoire PARTAGÉE de travail (niveau 2, comme le GroupChat d'AgentMBST mais résumé) : chaque rapport remis est
    ajouté au tableau de la tâche en cours ; les agents suivants le lisent au lieu que le superviseur recopie."""
    tache = ""
    if os.path.exists(ETAT_TACHE):
        try:
            tache = json.load(open(ETAT_TACHE, encoding="utf-8")).get("objectif", "")
        except ValueError:
            pass
    with open(TABLEAU, "a", encoding="utf-8") as f:
        f.write(json.dumps({"quand": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tache": tache,
                            "agent": agent, "version": version, "agent_id": agent_id, "contrat": contrat,
                            "rapport": msg.strip()[:4000]}, ensure_ascii=False) + "\n")


def type_depuis_journal(agent_id):
    """Repli si le hook ne reçoit pas agent_type (non garanti par la documentation) : le hook de LANCEMENT
    (journal_agents.sh, PostToolUse Agent) a noté agent_id → type ; on le retrouve ici."""
    if not agent_id or not os.path.exists(JOURNAL):
        return ""
    for ligne in reversed(open(JOURNAL, encoding="utf-8").read().splitlines()):
        try:
            x = json.loads(ligne)
        except ValueError:
            continue
        if x.get("evenement") == "lancement" and x.get("agent_id") and (
                x["agent_id"] == agent_id or agent_id.startswith(x["agent_id"]) or x["agent_id"].startswith(agent_id)):
            return x.get("agent", "")
    return ""


def main():
    try:
        d = json.load(sys.stdin)
    except ValueError:
        return 0
    agent = d.get("agent_type") or type_depuis_journal(d.get("agent_id"))
    reg = yaml.safe_load(open(os.path.join(RACINE, ".claude", "registre.yaml"), encoding="utf-8"))
    a = reg["agents"].get(agent)
    if a is None:                       # agent intégré ou type inconnu : pas de contrat
        if not agent:                   # type absent : le contrôle serait inopérant sans qu'on le sache → noté
            journal({"quand": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "evenement": "remise",
                     "agent": None, "contrat": "non_verifie", "raison": "agent_type absent de l'entrée du hook",
                     "cles": sorted(d)})
        return 0
    msg = (d.get("tool_input") or {}).get("message", "")
    fautes = controler(msg, a["contrat"])
    cle = d.get("agent_id") or agent
    essais = json.load(open(ESSAIS)) if os.path.exists(ESSAIS) else {}
    n = essais.get(cle, 0)
    journal({"quand": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "evenement": "remise",
             "agent": agent, "version": a.get("version"), "agent_id": d.get("agent_id"),
             "contrat": "ok" if not fautes else "ko", "essai": n + 1,
             "lignes": len([x for x in msg.splitlines() if x.strip()]), "fautes": fautes})
    if not fautes or n > 0:            # rapport REMIS : déposé sur le tableau partagé de la tâche (mémoire niveau 2)
        deposer_tableau(agent, a.get("version"), d.get("agent_id"), msg, "ok" if not fautes else "ko")
    if fautes and n == 0:
        essais[cle] = 1
        json.dump(essais, open(ESSAIS, "w"))
        print("Rapport non conforme au contrat de %s : %s. Corrige le rapport (même contenu, format respecté) et "
              "remets-le." % (agent, " ; ".join(fautes)), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
