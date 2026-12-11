#!/bin/sh
# Signature d'échec en UNE ligne, comparable d'un tour à l'autre (idée AgentMBST orchestrator.py:381-389 : même erreur
# deux fois → abandon). Usage : sh scripts/signature_echec.sh [tests/fichier.py]   → « OK » ou la 1re ligne d'échec.
cd "$(dirname "$0")/.." || exit 1
out=$(.venv/bin/python -m pytest -q --tb=line -p no:cacheprovider ${1:-tests} 2>&1)
code=$?
if [ $code -eq 0 ]; then echo "OK"; else echo "$out" | grep -m1 -E "^/|Error|assert" | sed "s|$PWD/||" | cut -c1-200; fi
exit $code
