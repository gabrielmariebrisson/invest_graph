"""Audit du système multi-agent selon la taxonomie MAST (Cemri et al., « Why Do Multi-Agent LLM Systems Fail? »,
arXiv 2503.13657 : 14 modes d'échec en 3 familles). Indicateurs AUTOMATIQUES tirés des journaux ; les modes qui
demandent un jugement sont listés « à juger » (lecture des tableaux archivés par le superviseur).

Sources : resultats/verification/journal_agents.jsonl (lancements, remises, contrats, tokens),
resultats/verification/tableaux/*.jsonl + tableau_partage.jsonl (rapports), tache_courante.json.
Usage : .venv/bin/python scripts/audit_mast.py   → resultats/verification/audit_mast.md (et affichage)
"""
import glob
import json
import os
import re
from collections import Counter
from datetime import datetime

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.environ.get("IG_VERIF_DIR") or os.path.join(RACINE, "resultats", "verification")

# mode MAST → (famille, contrôle(s) en place dans invest_graphe)
MODES = {
    "1.1 désobéir à la spécification de la tâche": ("spécification", "consigne via tache_courante.json ; contrat de sortie"),
    "1.2 désobéir au rôle": ("spécification", "outils par agent (registre) ; agents « lecture » sans Write/Edit (test)"),
    "1.3 répétition d'étapes": ("spécification", "cycle.py : ABANDON si même signature d'échec ; budget de tours"),
    "1.4 perte de l'historique": ("spécification", "tableau partagé + tache_courante.json (mémoire niveaux 2-3)"),
    "1.5 ignorer les conditions d'arrêt": ("spécification", "machine à états (états finaux TERMINE / ABANDON)"),
    "2.1 réinitialisation de la conversation": ("désalignement", "état persistant sur disque, pas dans un agent"),
    "2.2 ne pas demander de clarification": ("désalignement", "sortie « QUESTION : » acceptée par tous les contrats"),
    "2.3 dérive de la tâche": ("désalignement", "consigne courte + plafond de lignes ; À JUGER sur les rapports"),
    "2.4 rétention d'information": ("désalignement", "dépôt automatique de chaque rapport sur le tableau"),
    "2.5 ignorer l'apport d'un autre agent": ("désalignement", "règle commune « lis le tableau » ; À JUGER"),
    "2.6 décalage raisonnement / action": ("désalignement", "affirmations avec preuve + confiance ; À JUGER"),
    "3.1 arrêt prématuré": ("vérification", "verdict par pytest (cycle.py) ; barrière à 14 contrôles"),
    "3.2 vérification absente ou incomplète": ("vérification", "relecteur-code ‖ testeur ; tests ; banc d'essai"),
    "3.3 vérification erronée": ("vérification", "test ROUGE exigé avant correction (refus s'il passe déjà)"),
}


def lire_jsonl(chemins):
    out = []
    for p in chemins:
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                try:
                    out.append(json.loads(l))
                except ValueError:
                    pass
    return out


def main():
    j = lire_jsonl([os.path.join(V, "journal_agents.jsonl")])
    lanc = [x for x in j if x.get("evenement", "lancement") == "lancement"]
    rem = [x for x in j if x.get("evenement") == "remise"]
    rap = lire_jsonl(sorted(glob.glob(os.path.join(V, "tableaux", "*.jsonl"))) + [os.path.join(V, "tableau_partage.jsonl")])
    textes = [x.get("rapport", "") for x in rap]
    n_rem = len(rem) or 1
    ind = {
        "lancements d'agents": len(lanc),
        "remises vérifiées": len(rem),
        "contrats non conformes au 1er essai (1.1)": sum(x.get("contrat") == "ko" and x.get("essai") == 1 for x in rem),
        "contrats encore non conformes au 2e essai (1.1)": sum(x.get("contrat") == "ko" and x.get("essai", 1) > 1 for x in rem),
        "remises non vérifiées, type d'agent inconnu (3.2)": sum(x.get("contrat") == "non_verifie" for x in rem),
        "réponses QUESTION (2.2, bon signe)": sum(t.strip().startswith("QUESTION :") for t in textes),
        "rapports sans preuve chiffrée ni fichier:ligne (2.6)": sum(
            not re.search(r"\w+\.(py|md|csv|json|parquet)(:\d+)?|\d", t) for t in textes),
        "rapports en confiance basse (à revoir)": sum(bool(re.search(r"confiance\s*:\s*basse", t, re.I)) for t in textes),
    }
    par_agent = Counter(x.get("agent") for x in lanc)
    etat = {}
    p = os.path.join(V, "tache_courante.json")
    if os.path.exists(p):
        etat = json.load(open(p, encoding="utf-8"))
    lignes = ["# Audit MAST du système multi-agent (%s)" % datetime.now().strftime("%d/%m/%Y %H:%M"), "",
              "## Indicateurs automatiques", ""]
    lignes += ["- %s : %s" % (k, v) for k, v in ind.items()]
    if ind["remises vérifiées"]:
        lignes.append("- taux de conformité au 1er essai : %.0f %%" % (
            100 * (1 - ind["contrats non conformes au 1er essai (1.1)"] / n_rem)))
    if etat.get("raison"):
        lignes.append("- dernière tâche : %s (%s)" % (etat.get("etat"), etat.get("raison")))
    lignes += ["", "## Lancements par agent", ""] + ["- %s : %d" % (a, n) for a, n in par_agent.most_common()]
    lignes += ["", "## Les 14 modes MAST et nos contrôles", "", "| Mode | Famille | Contrôle en place |", "|---|---|---|"]
    lignes += ["| %s | %s | %s |" % (m, f, c) for m, (f, c) in MODES.items()]
    lignes += ["", "À JUGER par le superviseur (lecture des tableaux archivés) : 2.3, 2.5, 2.6 ; tout indicateur non nul "
               "ci-dessus mène à une correction (consigne d'agent, contrat ou test)."]
    out = os.path.join(V, "audit_mast.md")
    open(out, "w", encoding="utf-8").write("\n".join(lignes) + "\n")
    print("\n".join(lignes[:16]))
    print("… → %s" % out)


if __name__ == "__main__":
    main()
