#!/bin/sh
# Entraînements décidés par l'utilisateur le 29/11/2026, APRÈS la fin du plan (plan/10 A-E, vérifications) :
#   1. prédicteur du S&P 500 (scoreur AIPM) complet : 10 graines, réentraînement chaque mois, gel 2020-12 → scores.npz
#   2. son évaluation mois par mois contre le S&P 500 (entraînement hors échantillon, stress, validation)
#   3. RL gestionnaire PPO avec son GNN (encodeur de graphe de la politique), 3 graines, sur les mois d'entraînement,
#      puis déroulé sur la validation 2021-2022.
# Lazy Prices réintégré ; la période de test n'est jamais lue (ig/periodes.py).
cd "$(dirname "$0")/.." || exit 1
J=resultats/journaux
P=.venv/bin/python
# verdict de la dernière chaîne de reconstruction : OK et plus récent que le panneau (audit du 09/12/2026)
V=resultats/journaux/verdict_chaine.txt
if [ ! -f $V ] || ! grep -q "^OK" $V || [ donnees/derive/panneau.npz -nt $V ]; then
  echo "REFUS : pas de verdict OK de scripts/chaine_reconstruction.sh plus récent que le panneau" >&2; exit 1
fi
mkdir -p donnees/derive/entrainement
cp donnees/derive/panneau.npz donnees/derive/panneau_meta.json donnees/derive/entrainement/
export PANNEAU="$(pwd)/donnees/derive/entrainement/panneau.npz"
echo "prédicteur : début $(date)" > $J/entrainement_modeles.log
$P -u -W ignore -c "
import os
from ig import charger_config, scoreur
scoreur.walk_forward(charger_config(), nom='scores', path=os.environ['PANNEAU'])
" >> $J/entrainement_modeles.log 2>&1 || { echo "ÉCHEC prédicteur $(date)" >> $J/entrainement_modeles.log; exit 1; }
echo "prédicteur : fini $(date)" >> $J/entrainement_modeles.log
$P -u -W ignore scripts/evaluer_predicteur.py >> $J/entrainement_modeles.log 2>&1
echo "évaluation du prédicteur : finie $(date)" >> $J/entrainement_modeles.log
$P -u -W ignore scripts/entrainer_ppo.py 3 3 >> $J/entrainement_modeles.log 2>&1
echo "PPO : fini $(date)" >> $J/entrainement_modeles.log
$P -u -W ignore scripts/exporter_explorateur.py > $J/explorateur_apres_entrainement.log 2>&1
touch $J/entrainement_modeles_fini
