"""Garde-fou MÉMOIRE avant chaque lancement de sous-agent (hook PreToolUse « Agent ») — remplace l'agent
surveillant-ressources (30/11/2026 : 4 agents lancés pendant l'entraînement → 28 Mo de RAM libre, swap 5,4 / 6,1 Go).

Bloque (code 2, raison renvoyée au superviseur) si le swap libre est trop bas PENDANT qu'une tâche lourde tourne
(scoreur, PPO, reconstruction, Fino1/Ollama). MARGE (hystérésis, 30/11/2026 : le verdict changeait d'une minute à
l'autre autour du seuil) : bloque sous `memoire_min_swap_libre_mo` (1 200 Mo) ; une fois bloqué, n'autorise de
nouveau qu'au-dessus de `memoire_reprise_swap_libre_mo` (1 400 Mo). Le dernier verdict est gardé dans
IG_VERIF_DIR/.ressources_etat.json. IG_SWAP_LIBRE_MO et IG_TACHES_LOURDES forcent le swap et les tâches (tests).
Usage direct : python scripts/ressources.py   → affiche l'état et le verdict (code 0 = on peut lancer).
"""
import os
import re
import subprocess
import sys

import yaml

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOURDES = {"scoreur.walk_forward": "prédicteur (walk-forward)", "entrainer_ppo": "PPO", "reconstruire_panneau":
           "reconstruction du panneau", "llama-server": "Fino1 (Ollama)", "fino1_": "lecture Fino1",
           "verification_une_epoque": "banc d'essai"}


def swap_libre_mo():
    if os.environ.get("IG_SWAP_LIBRE_MO"):
        return float(os.environ["IG_SWAP_LIBRE_MO"])
    out = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"free = ([\d.,]+)M", out)
    return float(m.group(1).replace(",", ".")) if m else None


def taches_lourdes():
    """Seulement les VRAIS processus python / llama-server (pas une ligne de shell qui cite le nom d'un script :
    faux positif du 30/11, « PPO » détecté dans la commande qui lançait pgrep)."""
    if "IG_TACHES_LOURDES" in os.environ:          # tests : liste imposée (vide = aucune)
        return [x for x in os.environ["IG_TACHES_LOURDES"].split(",") if x]
    out = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout.splitlines()
    vrais = [l for l in out if os.path.basename(l.split(" ", 1)[0]).startswith(("python", "llama-server"))]
    return sorted({nom for motif, nom in LOURDES.items() if any(motif in l for l in vrais)})


def main():
    import json
    b = yaml.safe_load(open(os.path.join(RACINE, ".claude", "registre.yaml"), encoding="utf-8"))["budgets"]
    bas = b.get("memoire_min_swap_libre_mo", 1200)
    haut = max(b.get("memoire_reprise_swap_libre_mo", bas), bas)
    verif = os.environ.get("IG_VERIF_DIR") or os.path.join(RACINE, "resultats", "verification")
    fe = os.path.join(verif, ".ressources_etat.json")
    try:
        bloque_avant = json.load(open(fe)).get("bloque", False)
    except (OSError, ValueError):
        bloque_avant = False
    libre, lourdes = swap_libre_mo(), taches_lourdes()
    seuil = haut if bloque_avant else bas          # hystérésis : il faut plus de marge pour sortir du blocage
    bloque = bool(lourdes) and libre is not None and libre < seuil
    os.makedirs(verif, exist_ok=True)
    json.dump({"bloque": bloque, "swap_libre_mo": libre}, open(fe, "w"))
    etat = "swap libre %s Mo (blocage sous %d, reprise au-dessus de %d ; état précédent : %s) ; tâches lourdes : %s" % (
        "?" if libre is None else "%.0f" % libre, bas, haut, "BLOQUÉ" if bloque_avant else "autorisé",
        ", ".join(lourdes) or "aucune")
    if bloque:
        print("MÉMOIRE : lancement d'agent bloqué — %s. Attendre la fin de la tâche lourde, ou faire le travail sans "
              "sous-agent si c'est léger." % etat, file=sys.stderr)
        return 2
    if sys.stdin.isatty():
        print("OK — " + etat)
    return 0


if __name__ == "__main__":
    sys.exit(main())
