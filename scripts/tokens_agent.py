"""Hook SubagentStop : tokens RÉELLEMENT consommés par un sous-agent (somme des « usage » de sa transcription),
rattachés à la tâche en cours → journal_agents.jsonl (événement « fin »).

But (état de l'art : le volume de tokens explique l'essentiel de la performance multi-agent) : mesurer chez nous si
plus de tokens donne de meilleurs résultats — `scripts/resume_agents.sh` croise tokens, contrats et banc d'essai.
Entrée : JSON du hook (agent_type, agent_id, agent_transcript_path). Ne bloque jamais (code 0).
"""
import json
import os
import sys
from datetime import datetime, timezone

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIF = os.environ.get("IG_VERIF_DIR") or os.path.join(RACINE, "resultats", "verification")


def compter(chemin):
    """Somme des champs usage (entrée, sortie, cache) de toutes les réponses du modèle dans la transcription."""
    tot = {"entree": 0, "sortie": 0, "cache_lu": 0, "cache_ecrit": 0, "requetes": 0}
    vus = set()
    for l in open(chemin, encoding="utf-8"):
        try:
            x = json.loads(l)
        except ValueError:
            continue
        m = x.get("message") if isinstance(x.get("message"), dict) else x
        u = m.get("usage") if isinstance(m, dict) else None
        if not isinstance(u, dict):
            continue
        ident = m.get("id") or x.get("uuid")           # une même réponse peut apparaître sur plusieurs lignes
        if ident in vus:
            continue
        vus.add(ident)
        tot["entree"] += int(u.get("input_tokens") or 0)
        tot["sortie"] += int(u.get("output_tokens") or 0)
        tot["cache_lu"] += int(u.get("cache_read_input_tokens") or 0)
        tot["cache_ecrit"] += int(u.get("cache_creation_input_tokens") or 0)
        tot["requetes"] += 1
    tot["total"] = tot["entree"] + tot["sortie"] + tot["cache_lu"] + tot["cache_ecrit"]
    return tot


def main():
    try:
        d = json.load(sys.stdin)
    except ValueError:
        return 0
    chemin = os.path.expanduser(d.get("agent_transcript_path") or "")
    if not chemin or not os.path.exists(chemin):
        return 0
    tache = ""
    p = os.path.join(VERIF, "tache_courante.json")
    if os.path.exists(p):
        try:
            tache = json.load(open(p, encoding="utf-8")).get("objectif", "")
        except ValueError:
            pass
    e = {"quand": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "evenement": "fin",
         "agent": d.get("agent_type") or "", "agent_id": d.get("agent_id") or "", "tache": tache}
    e.update(compter(chemin))
    os.makedirs(VERIF, exist_ok=True)
    with open(os.path.join(VERIF, "journal_agents.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
