"""DEC-65 : extension des données à 1999-01. 1) univers depuis 1999 ; 2) cours Yahoo depuis 1999 (nouveau dossier
donnees/brut/prix_1999, historique complet jusqu'à aujourd'hui) ; 3) cours Tiingo des nouveaux radiés (quota gratuit)."""
import os
import subprocess
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import prix, univers  # noqa: E402

df = univers.resoudre(chemin("donnees", "brut", "sec"), debut="1999-01-01")
print("univers depuis 1999 :", df["mode"].value_counts().to_dict(), flush=True)
t = set(df["yahoo"].dropna()) | set(df.loc[df["mode"] == "sans_cours", "symbole"].map(univers.base_symbole).str.replace(".", "-"))
print("symboles Yahoo à demander :", len(t), flush=True)
prix.telecharger(sorted(t), "1999-01-01", dossier=chemin("donnees", "brut", "prix_1999"))
print("Yahoo terminé ; lancement de Tiingo", flush=True)
subprocess.run([sys.executable, "-u", chemin("scripts", "telecharger_tiingo.py")], check=False)
