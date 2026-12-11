#!/bin/sh
# Bilan du système multi-agent : par agent, lancements, remises conformes, tokens réels ; puis banc d'essai.
# Sert à vérifier que « plus de tokens » donne « plus d'efficacité » (choix de l'utilisateur), et à endormir un agent
# inutile. Usage : sh scripts/resume_agents.sh
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python - <<'PY'
import json, os
from collections import defaultdict
V = os.environ.get("IG_VERIF_DIR") or "resultats/verification"
f = os.path.join(V, "journal_agents.jsonl")
if not os.path.exists(f):
    print("aucun lancement noté"); raise SystemExit
a = defaultdict(lambda: {"lanc": 0, "rem": 0, "ok": 0, "tok": 0, "sortie": 0, "fins": 0})
for l in open(f, encoding="utf-8"):
    try:
        x = json.loads(l)
    except ValueError:
        continue
    s = a[x.get("agent") or "?"]
    ev = x.get("evenement", "lancement")
    if ev == "lancement":
        s["lanc"] += 1
    elif ev == "remise":
        s["rem"] += 1; s["ok"] += x.get("contrat") == "ok"
    elif ev == "fin":
        s["fins"] += 1; s["tok"] += x.get("total", 0); s["sortie"] += x.get("sortie", 0)
print("%-28s %6s %8s %10s %14s %12s" % ("agent", "lancés", "remises", "conformes", "tokens réels", "par remise"))
for n, s in sorted(a.items(), key=lambda kv: -kv[1]["tok"]):
    par = "%d" % (s["tok"] / s["fins"]) if s["fins"] else "—"
    print("%-28s %6d %8d %10s %14s %12s" % (n, s["lanc"], s["rem"], "%d/%d" % (s["ok"], s["rem"]) if s["rem"] else "—",
                                            "{:,}".format(s["tok"]).replace(",", " ") if s["fins"] else "—", par))
print("(tokens réels = entrée + sortie + cache relu + cache écrit, mesurés par le hook SubagentStop)")
PY
[ -f resultats/verification/banc_agents.jsonl ] && .venv/bin/python scripts/banc_agents.py score
exit 0
