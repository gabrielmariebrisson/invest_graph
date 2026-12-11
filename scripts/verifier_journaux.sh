#!/bin/sh
# Contrôle GRATUIT (sans modèle) des journaux d'une chaîne : échecs, y compris silencieux (30/11/2026 : export du
# graphe, banc d'essai et PDF avaient échoué alors que la chaîne avait écrit « fini »).
# Usage : sh scripts/verifier_journaux.sh [HH:MM]   → journaux modifiés depuis HH:MM aujourd'hui (défaut : 2 h)
# Code de sortie : 0 si aucun échec, 1 sinon.
cd "$(dirname "$0")/.." || exit 1
J=resultats/journaux
if [ -n "$1" ]; then
  REF=$(mktemp); touch -t "$(date +%Y%m%d)$(echo "$1" | tr -d :)" "$REF"
else
  REF=$(mktemp); touch -t "$(date -v-2H +%Y%m%d%H%M)" "$REF"
fi
echec=0
for f in $(find $J -name "*.log" -newer "$REF" | sort); do
  # orchestrateur.log s'allonge d'une relance à l'autre : seules ses 3 dernières lignes comptent
  case "$f" in *orchestrateur.log) n=$(tail -3 "$f" | grep -cE "ÉCHEC|échec") ;;
    *) n=$(grep -cE "Traceback|^usage:|Error:|ÉCHEC|Killed|No such file" "$f") ;; esac
  if [ "$n" -gt 0 ]; then
    echo "ÉCHEC  $(basename "$f") : $(grep -m1 -E "Traceback|^usage:|Error:|ÉCHEC|Killed|No such file" "$f" | cut -c1-150)"
    echec=1
  else
    echo "OK     $(basename "$f") : $(tail -1 "$f" | cut -c1-110)"
  fi
done
rm -f "$REF"
exit $echec
