#!/bin/sh
# Chaîne de reconstruction GÉNÉRIQUE (modèle : chaîne du 09/12/2026, 197 tests et 14 contrôles verts) : reconstruction,
# banc d'essai, tests, barrière de contrôles, pertinence, graphe visuel, explorateur. À lancer DÉTACHÉE :
#   nohup caffeinate -i sh scripts/chaine_reconstruction.sh [--depuis-sec|--depuis-permno] > /dev/null 2>&1 &
# --depuis-sec : comptes SEC et en-têtes ré-extraits (après une modification de sec.py / entetes.py) ;
# --depuis-permno (défaut) : panneau seul. Journaux : resultats/journaux/*_<AAAAMMJJ_HHMM>.log, résumé chaine_<…>.log.
cd "$(dirname "$0")/.." || exit 1
DEPUIS=${1:---depuis-permno}
T=$(date +%Y%m%d_%H%M)
J=resultats/journaux; P=.venv/bin/python; L=$J/chaine_$T.log
echo "début $(date) ($DEPUIS)" > $L
$P -u -W ignore scripts/reconstruire_panneau.py $DEPUIS > $J/reconstruction_$T.log 2>&1 || { echo "ÉCHEC reconstruction $(date)" >> $L; exit 1; }
echo "reconstruction finie $(date)" >> $L
$P -u -W ignore scripts/verification_une_epoque.py > $J/banc_$T.log 2>&1 && $P -u -W ignore scripts/exporter_verification.py >> $J/banc_$T.log 2>&1; echo "banc : code $? $(date)" >> $L
$P -m pytest -q tests > $J/tests_$T.log 2>&1; echo "tests : $(tail -1 $J/tests_$T.log) $(date)" >> $L
$P -u -W ignore scripts/controles_apres_reconstruction.py > $J/controles_$T.log 2>&1; echo "contrôles : $(grep -c '^OK' $J/controles_$T.log) OK, $(grep -c 'ÉCHEC' $J/controles_$T.log) échecs $(date)" >> $L
$P -u -W ignore scripts/pertinence.py > $J/pertinence_$T.log 2>&1; echo "pertinence : code $? $(date)" >> $L
$P -u -W ignore scripts/exporter_graphe.py ladybug > $J/graphe_$T.log 2>&1; echo "graphe : code $? $(date)" >> $L
$P -u -W ignore scripts/exporter_explorateur.py > $J/explorateur_$T.log 2>&1; echo "explorateur : code $? $(date)" >> $L
$P -u -W ignore scripts/stats_donnees_manquantes.py > $J/rapport_$T.log 2>&1 && $P -u -W ignore scripts/rapport_donnees_manquantes.py donnees/derive/stats_manquants.json >> $J/rapport_$T.log 2>&1; echo "rapport des données manquantes (HTML + PDF) : code $? $(date)" >> $L
# verdict (audit de l'architecte du 09/12/2026) : OK seulement si tous les tests passent et aucun contrôle n'échoue ;
# entrainer_modeles.sh refuse de démarrer sans un verdict OK plus récent que le panneau
if grep -q " passed" $J/tests_$T.log && ! grep -qE "failed|error" $J/tests_$T.log && ! grep -q "ÉCHEC" $J/controles_$T.log; then
  echo "OK $(date) $T" > resultats/journaux/verdict_chaine.txt; echo "VERDICT OK" >> $L
else
  echo "ÉCHEC $(date) $T" > resultats/journaux/verdict_chaine.txt; echo "VERDICT ÉCHEC (tests ou contrôles)" >> $L
fi
echo "CHAINE FINIE $(date)" >> $L
