#!/bin/sh
# Alpha Vantage EARNINGS (consensus avant publication) : 25 symboles par jour (offre gratuite), jusqu'à épuisement.
# Lancé détaché le 08/12/2026 (accord utilisateur) : nohup sh scripts/alphavantage_quotidien.sh &
cd "$(dirname "$0")/.." || exit 1
J=resultats/journaux/alphavantage_quotidien.log
while true; do
  echo "== $(date)" >> $J
  .venv/bin/python -u scripts/telecharger_alphavantage.py --n 25 >> $J 2>&1
  grep -q "^0 symboles restants" $J && { echo "FINI $(date)" >> $J; exit 0; }
  sleep 87000
done
