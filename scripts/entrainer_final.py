"""Entraînement FINAL d'un scoreur choisi par l'ablation (étape 2, décision de l'utilisateur du 10/12/2026 : les 2
meilleures variantes + le GNN, puis le PPO sur chacun).

Walk-forward officiel (ig/scoreur.walk_forward) avec les réglages de la variante (scripts/ablation_sources.py :
REGLAGES, MODELES, VARIANTES) : réentraînement CHAQUE mois jusqu'à geler_apres (2020-12), puis modèle GELÉ qui note
chaque mois jusqu'au dernier mois lisible (verrou de la période de test, ig/periodes.py). Les mois de validation sont
notés, jamais appris. Sortie : donnees/derive/scores_<variante>.npz (brut par graine, note combinée, σ entre graines),
lue par le PPO et l'évaluation avec SCORES=scores_<variante> SOURCES_SANS=<sources retirées>.

Refuse de démarrer sans un verdict de chaîne OK plus récent que le panneau (comme entrainer_modeles.sh).

Usage : python scripts/entrainer_final.py <variante> [graines=30]   (SCOREUR_PROCESSUS, SCOREUR_FILS)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import charger_config, chemin  # noqa: E402
from ig import scoreur  # noqa: E402
from ablation_sources import MODELES, REGLAGES, VARIANTES  # noqa: E402


def verdict_ok():
    v = chemin("resultats", "journaux", "verdict_chaine.txt")
    pan = chemin("donnees", "derive", "panneau.npz")
    return (os.path.exists(v) and open(v).read().startswith("OK")
            and os.path.getmtime(v) >= os.path.getmtime(pan))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    nom = sys.argv[1]
    graines = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    if nom not in VARIANTES:
        raise SystemExit("variante inconnue : " + nom)
    if not verdict_ok():
        if not os.environ.get("SANS_VERDICT"):
            raise SystemExit("verdict de chaîne absent, en échec ou plus ancien que le panneau : lancer la chaîne d'abord")
        # contournement TRACÉ (relecteur-code, 10/12/2026)
        import datetime
        with open(chemin("resultats", "journaux", "sans_verdict.log"), "a") as f_:
            f_.write("%s entrainer_final %s : verdict de chaîne contourné (SANS_VERDICT)\n" % (
                datetime.datetime.now().isoformat(timespec="seconds"), nom))
        print("ATTENTION : verdict de chaîne contourné (noté dans resultats/journaux/sans_verdict.log)", flush=True)
    cfg = charger_config()
    cfg["scoreur"].update(REGLAGES.get(nom, {}))
    cfg["scoreur"]["graines"] = graines
    cfg["scoreur"]["processus"] = int(os.environ.get("SCOREUR_PROCESSUS", cfg["scoreur"].get("processus", 2)))
    sans = VARIANTES.get(nom, [])
    print("entraînement final de %s : %d graines, réglages %s, modèle %s, sources retirées %s" % (
        nom, graines, REGLAGES.get(nom, {}), MODELES.get(nom, {}), sans), flush=True)
    scoreur.walk_forward(cfg, variante=MODELES.get(nom), nom="scores_" + nom, sans=sans)
    print("écrit : donnees/derive/scores_%s.npz — PPO : SCORES=scores_%s SOURCES_SANS=%s" % (
        nom, nom, ",".join(sans)), flush=True)


if __name__ == "__main__":
    main()
