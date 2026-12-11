"""Lance une requête Cypher sur la base LadybugDB du graphe (resultats/export/graphe.lbdb) et affiche le résultat.

Usage :
  .venv/bin/python scripts/requete_graphe.py "MATCH (e:Entreprise {ticker:'AAPL'}) RETURN e.nom"
  .venv/bin/python scripts/requete_graphe.py --exemple voisins      # requêtes prêtes : voir EXEMPLES
Construire la base d'abord : .venv/bin/python scripts/exporter_graphe.py ladybug
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

EXEMPLES = {
    # voisins d'Apple par type de lien, en décembre 2019
    "voisins": """
        MATCH (:Entreprise {ticker:'AAPL'})<-[:DE]-(s:Etat {mois:'2019-12'})-[r:CORRELATION|CONCURRENT|BREVETS]-(t:Etat)-[:DE]->(x:Entreprise)
        RETURN label(r) AS lien, x.ticker AS ticker, x.nom AS nom, round(r.poids, 3) AS poids
        ORDER BY lien, poids DESC""",
    # concurrents des concurrents de Microsoft (2 sauts), décembre 2019
    "concurrents2": """
        MATCH (:Entreprise {ticker:'MSFT'})<-[:DE]-(s:Etat {mois:'2019-12'})-[:CONCURRENT]-(c:Etat)-[:CONCURRENT]-(c2:Etat)-[:DE]->(x:Entreprise)
        WHERE c2.id <> s.id
        RETURN x.ticker AS ticker, x.nom AS nom, count(*) AS chemins ORDER BY chemins DESC LIMIT 10""",
    # plus court chemin entre deux entreprises le même mois, tous liens confondus
    "chemin": """
        MATCH (:Entreprise {ticker:'XOM'})<-[:DE]-(a:Etat {mois:'2019-12'}),
              (:Entreprise {ticker:'AAPL'})<-[:DE]-(b:Etat {mois:'2019-12'})
        MATCH p = (a)-[:CORRELATION|CONCURRENT|BREVETS* SHORTEST 1..6]-(b)
        RETURN properties(nodes(p), 'id') AS etapes, properties(rels(p), '_LABEL') AS liens""",
    # évolution d'Apple : poids d'indice et momentum 12-1 (rang du mois), chaque décembre
    "historique": """
        MATCH (:Entreprise {ticker:'AAPL'})<-[:DE]-(s:Etat) WHERE s.mois ENDS WITH '-12'
        RETURN s.mois AS mois, round(s.poids_indice * 100, 2) AS poids_pct, round(s.a_mom_12_1, 3) AS mom_12_1
        ORDER BY mois""",
    # taille des secteurs en décembre 2019
    "secteurs": """
        MATCH (s:Etat {mois:'2019-12'})-[:DANS_SECTEUR]->(sec:Secteur)
        RETURN sec.nom AS secteur, count(*) AS membres, round(sum(s.poids_indice) * 100, 1) AS poids_pct
        ORDER BY poids_pct DESC LIMIT 10""",
    # actionnaires communs d'Apple, filtre choisi dans la requête : sans gérants indiciels, 5 plus forts
    # (remplacer fcap_hors_indiciels par fcap_tous pour inclure Vanguard / BlackRock / State Street, LIMIT pour k)
    "actionnaires": """
        MATCH (:Entreprise {ticker:'AAPL'})<-[:DE]-(s:Etat {mois:'2019-12'})-[r:ACTIONNAIRES_CANDIDATS]-(t:Etat)-[:DE]->(x:Entreprise)
        RETURN x.ticker AS ticker, x.nom AS nom, round(r.fcap_hors_indiciels, 4) AS sans_indiciels,
               round(r.fcap_tous, 4) AS avec_indiciels, r.n_communs AS gerants_communs
        ORDER BY sans_indiciels DESC LIMIT 5""",
    # lecture directe d'un Parquet, sans import (LOAD FROM)
    "parquet": """
        LOAD FROM '%s'
        WHERE mois = '2019-12'
        RETURN count(*) AS aretes_concurrents""" % chemin("resultats", "export", "parquet", "rel_concurrent.parquet"),
}


def connexion():
    import ladybug as lb
    return lb.Connection(lb.Database(chemin("resultats", "export", "graphe.lbdb"), read_only=True))


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)
    if len(sys.argv) >= 3 and sys.argv[1] == "--exemple":
        q = EXEMPLES[sys.argv[2]]
    elif len(sys.argv) >= 2:
        q = sys.argv[1]
    else:
        sys.exit(__doc__ + "\nExemples : " + ", ".join(EXEMPLES))
    print(connexion().execute(q).get_as_df().to_string(index=False))


if __name__ == "__main__":
    main()
