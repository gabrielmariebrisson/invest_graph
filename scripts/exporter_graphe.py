"""Export du graphe mensuel : LadybugDB (par défaut : Parquet + base Cypher embarquée, sans Java ni serveur, DEC-70),
GraphML (un fichier par mois, pour Gephi) ou Neo4j (CSV + import).

Contenu : les membres disponibles du mois (nœuds) avec leurs attributs (rangs du mois, −0,5 à +0,5), secteur FF49 et
ville datés, poids dans l'indice ; les arêtes des 3 relations (corrélation résiduelle, concurrents TNIC, brevets)
avec leur poids. AUCUN rendement n'est exporté. Par défaut, rien après la fin de la validation (verrou du test).

Usage :
  .venv/bin/python scripts/exporter_graphe.py ladybug          # Parquet + base resultats/export/graphe.lbdb
  .venv/bin/python scripts/exporter_graphe.py graphml --mois 2019-12 [--mois 2016-12 …]
  .venv/bin/python scripts/exporter_graphe.py neo4j            # tous les mois utilisables jusqu'à la validation
Sorties : resultats/export/graphml/graphe_<mois>.graphml ; resultats/export/neo4j/*.csv + import.cypher
"""
import argparse
import os
import re
import sys

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees.panneau import Panneau  # noqa: E402
from ig.periodes import mois as _mois  # noqa: E402
from exporter_explorateur import noms_ff49, noms_societes  # noqa: E402

NOMS_TYPES = {"correlation": "CORRELATION", "tnic": "CONCURRENT", "brevets": "BREVETS", "clients": "CLIENT",
              "fournisseurs": "FOURNISSEUR", "preteurs": "PRETEUR", "emprunteurs": "EMPRUNTEUR",
              "partenaires": "PARTENAIRE", "contrats": "CONTRATS", "amont_vtnic": "AMONT_VTNIC",
              "aval_vtnic": "AVAL_VTNIC", "dirigeants_communs": "DIRIGEANTS", "evenements": "EVENEMENT", "co_mentions": "CO_MENTION", "actionnaires_communs": "ACTIONNAIRES"}   # ACTIONNAIRES : vue filtrée
TYPES = list(NOMS_TYPES.values())   # remplacé par l'ordre du panneau dans main()


def mois_autorises(p, cfg, fin=None):
    debut = _mois(cfg["periodes"]["premier_mois_attributs"])
    fin = _mois(fin or cfg["periodes"]["validation"][1])
    return [m for m in p.mois if debut <= m <= fin and p.dispo[p.indice_mois(m)].any()]


def contexte(p):
    t = np.array(p.meta["tickers"])
    noms = noms_societes(t)
    ff = noms_ff49()
    villes = p.meta.get("villes", {})
    return t, noms, ff, villes


def groupes(p, a):
    s = p.secteur[a] if p.secteur.ndim >= 2 else p.secteur
    if s.ndim == 2:
        return s[:, 0], (s[:, 1] if s.shape[1] > 1 else np.full(p.N, -1))
    return s, np.full(p.N, -1)


def aretes_du_mois(p, a):
    idx = set(np.where(p.dispo[a])[0].tolist())
    vo = p.voisins[a] if p.voisins.ndim == 4 else p.voisins[a][:, None, :]
    pv = p.poids_v[a] if p.poids_v.ndim == 4 else p.poids_v[a][:, None, :]
    vus, out = set(), []
    for r in range(vo.shape[1]):
        for i in idx:
            for k in range(vo.shape[2]):
                j = int(vo[i, r, k])
                if j < 0 or j not in idx or j == i:
                    continue
                cle = (r, min(i, j), max(i, j))
                if cle not in vus:
                    vus.add(cle)
                    out.append((i, j, r, float(pv[i, r, k])))
    return out


def nom_xml(c):
    return re.sub(r"[^A-Za-z0-9_]", "_", c)


def graphml(p, liste_mois):
    t, noms, ff, villes = contexte(p)
    dest = chemin("resultats", "export", "graphml")
    os.makedirs(dest, exist_ok=True)
    for m in liste_mois:
        a = p.indice_mois(m)
        sect, ville = groupes(p, a)
        G = nx.Graph(mois=str(m), date_decision=p.meta["dates_decision"][a],
                     description="Graphe invest_graphe : membres du S&P 500 point-in-time ; attributs = rangs du mois")
        for i in np.where(p.dispo[a])[0]:
            att = {"ticker": re.sub(r"^[TFK]:", "", t[i]), "nom": str(noms[t[i]]), "radie": bool(t[i][:2] in ("T:", "F:", "K:")),
                   "poids_indice": float(p.w_idx[a, i]),
                   "secteur": ff.get(int(sect[i]), "inconnu") if sect[i] >= 0 else "inconnu",
                   "ville": villes.get(str(int(ville[i])), "inconnue")}
            att.update({nom_xml(c): float(p.X[a, i, k]) for k, c in enumerate(p.colonnes)})
            G.add_node(t[i], **att)
        for i, j, r, w in aretes_du_mois(p, a):
            # plusieurs relations possibles entre deux entreprises : une arête par couple, types cumulés
            if G.has_edge(t[i], t[j]):
                e = G[t[i]][t[j]]
                e["types"] += "," + TYPES[r]
                e["poids_" + TYPES[r].lower()] = w
            else:
                G.add_edge(t[i], t[j], types=TYPES[r], **{"poids_" + TYPES[r].lower(): w})
        f = os.path.join(dest, "graphe_%s.graphml" % m)
        nx.write_graphml(G, f)
        print("  %s : %d nœuds, %d arêtes → %s" % (m, G.number_of_nodes(), G.number_of_edges(), f), flush=True)


CYPHER = """// Variante LOAD CSV (nécessite le plugin APOC). Sans plugin, préférer admin/importer.sh (neo4j-admin import).
// Import invest_graphe dans Neo4j 5 (copier les CSV dans le dossier « import » de la base).
// Modèle : (:Entreprise) fixe ; un (:Etat) par entreprise et par mois (attributs du mois) ;
// (:Etat)-[:DE]->(:Entreprise) ; (:Etat)-[:DANS_SECTEUR]->(:Secteur) ; (:Etat)-[:A_SON_SIEGE]->(:Ville) ;
// (:Etat)-[:CORRELATION|CONCURRENT|BREVETS {poids}]->(:Etat) entre états du MÊME mois.
CREATE CONSTRAINT entreprise_id IF NOT EXISTS FOR (e:Entreprise) REQUIRE e.id IS UNIQUE;
CREATE CONSTRAINT etat_id IF NOT EXISTS FOR (s:Etat) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT secteur_id IF NOT EXISTS FOR (s:Secteur) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT ville_id IF NOT EXISTS FOR (v:Ville) REQUIRE v.id IS UNIQUE;
CREATE INDEX etat_mois IF NOT EXISTS FOR (s:Etat) ON (s.mois);

LOAD CSV WITH HEADERS FROM 'file:///entreprises.csv' AS r
MERGE (e:Entreprise {id: r.id}) SET e.ticker = r.ticker, e.nom = r.nom, e.radie = (r.radie = 'true');

LOAD CSV WITH HEADERS FROM 'file:///secteurs.csv' AS r
MERGE (s:Secteur {id: toInteger(r.id)}) SET s.nom = r.nom;

LOAD CSV WITH HEADERS FROM 'file:///villes.csv' AS r
MERGE (v:Ville {id: toInteger(r.id)}) SET v.nom = r.nom;

LOAD CSV WITH HEADERS FROM 'file:///etats.csv' AS r
CALL (r) {
  MATCH (e:Entreprise {id: r.entreprise})
  CREATE (s:Etat {id: r.id, mois: r.mois, date_decision: date(r.date_decision),
                  poids_indice: toFloat(r.poids_indice)})
  SET s += apoc.map.fromPairs([k IN keys(r) WHERE k STARTS WITH 'a_' | [k, toFloat(r[k])]])
  CREATE (s)-[:DE]->(e)
  WITH s, r
  OPTIONAL MATCH (sec:Secteur {id: toInteger(r.secteur)})
  FOREACH (_ IN CASE WHEN sec IS NULL THEN [] ELSE [1] END | CREATE (s)-[:DANS_SECTEUR]->(sec))
  WITH s, r
  OPTIONAL MATCH (v:Ville {id: toInteger(r.ville)})
  FOREACH (_ IN CASE WHEN v IS NULL THEN [] ELSE [1] END | CREATE (s)-[:A_SON_SIEGE]->(v))
} IN TRANSACTIONS OF 2000 ROWS;

LOAD CSV WITH HEADERS FROM 'file:///aretes.csv' AS r
CALL (r) {
  MATCH (a:Etat {id: r.source}), (b:Etat {id: r.cible})
  CALL apoc.create.relationship(a, r.type, {poids: toFloat(r.poids), mois: r.mois}, b) YIELD rel
  RETURN count(rel) AS n
} IN TRANSACTIONS OF 5000 ROWS
RETURN sum(n);

// Exemple : concurrents et voisins de brevets d'Apple en décembre 2019
// MATCH (e:Entreprise {ticker:'AAPL'})<-[:DE]-(s:Etat {mois:'2019-12'})-[r:CONCURRENT|BREVETS]-(t)-[:DE]->(x)
// RETURN type(r), x.ticker, x.nom, r.poids ORDER BY r.poids DESC;
"""


def neo4j(p, liste_mois):
    t, noms, ff, villes = contexte(p)
    dest = chemin("resultats", "export", "neo4j")
    os.makedirs(dest, exist_ok=True)
    cols = ["a_" + nom_xml(c) for c in p.colonnes]
    etats, aretes, vus = [], [], set()
    for m in liste_mois:
        a = p.indice_mois(m)
        sect, ville = groupes(p, a)
        for i in np.where(p.dispo[a])[0]:
            vus.add(i)
            ligne = {"id": "%s|%s" % (t[i], m), "entreprise": t[i], "mois": str(m),
                     "date_decision": p.meta["dates_decision"][a], "poids_indice": float(p.w_idx[a, i]),
                     "secteur": int(sect[i]), "ville": int(ville[i])}
            ligne.update({c: round(float(v), 4) for c, v in zip(cols, p.X[a, i])})
            etats.append(ligne)
        for i, j, r, w in aretes_du_mois(p, a):
            aretes.append(("%s|%s" % (t[i], m), "%s|%s" % (t[j], m), TYPES[r], round(w, 5), str(m)))
    pd.DataFrame([{"id": t[i], "ticker": re.sub(r"^[TFK]:", "", t[i]), "nom": noms[t[i]],
                   "radie": str(t[i][:2] in ("T:", "F:", "K:")).lower()} for i in sorted(vus)]).to_csv(
        os.path.join(dest, "entreprises.csv"), index=False)
    pd.DataFrame(etats).to_csv(os.path.join(dest, "etats.csv"), index=False)
    pd.DataFrame(aretes, columns=["source", "cible", "type", "poids", "mois"]).to_csv(
        os.path.join(dest, "aretes.csv"), index=False)
    pd.DataFrame([{"id": k, "nom": v} for k, v in ff.items()]).to_csv(os.path.join(dest, "secteurs.csv"), index=False)
    pd.DataFrame([{"id": int(k), "nom": v} for k, v in villes.items()]).to_csv(os.path.join(dest, "villes.csv"),
                                                                              index=False)
    open(os.path.join(dest, "import.cypher"), "w").write(CYPHER)
    admin(dest)
    print("Neo4j : %d mois, %d entreprises, %d états, %d arêtes → %s" % (len(liste_mois), len(vus), len(etats),
                                                                          len(aretes), dest), flush=True)


def admin(dest):
    """Fichiers pour l'import en masse natif (neo4j-admin database import full) : en-têtes typés, sans plugin."""
    d = os.path.join(dest, "admin")
    os.makedirs(d, exist_ok=True)
    e = pd.read_csv(os.path.join(dest, "entreprises.csv"))
    e = e.rename(columns={"id": "id:ID(Entreprise)", "radie": "radie:boolean"})
    e[":LABEL"] = "Entreprise"
    e.to_csv(os.path.join(d, "noeuds_entreprises.csv"), index=False)
    for nom, lab in (("secteurs", "Secteur"), ("villes", "Ville")):
        x = pd.read_csv(os.path.join(dest, nom + ".csv")).rename(columns={"id": "id:ID(%s)" % lab})
        x[":LABEL"] = lab
        x.to_csv(os.path.join(d, "noeuds_%s.csv" % nom), index=False)
    s = pd.read_csv(os.path.join(dest, "etats.csv"))
    n = s.drop(columns=["entreprise", "secteur", "ville"]).rename(columns={
        "id": "id:ID(Etat)", "date_decision": "date_decision:date", "poids_indice": "poids_indice:float"})
    n = n.rename(columns={c: c + ":float" for c in n.columns if c.startswith("a_")})
    n[":LABEL"] = "Etat"
    n.to_csv(os.path.join(d, "noeuds_etats.csv"), index=False)
    pd.DataFrame({":START_ID(Etat)": s["id"], ":END_ID(Entreprise)": s["entreprise"], ":TYPE": "DE"}).to_csv(
        os.path.join(d, "liens_de.csv"), index=False)
    x = s[s["secteur"] >= 0]
    pd.DataFrame({":START_ID(Etat)": x["id"], ":END_ID(Secteur)": x["secteur"], ":TYPE": "DANS_SECTEUR"}).to_csv(
        os.path.join(d, "liens_secteur.csv"), index=False)
    x = s[s["ville"] >= 0]
    pd.DataFrame({":START_ID(Etat)": x["id"], ":END_ID(Ville)": x["ville"], ":TYPE": "A_SON_SIEGE"}).to_csv(
        os.path.join(d, "liens_ville.csv"), index=False)
    a = pd.read_csv(os.path.join(dest, "aretes.csv")).rename(columns={
        "source": ":START_ID(Etat)", "cible": ":END_ID(Etat)", "type": ":TYPE", "poids": "poids:float"})
    a.to_csv(os.path.join(d, "liens_aretes.csv"), index=False)
    open(os.path.join(d, "importer.sh"), "w").write("""#!/bin/sh
# Import en masse dans une base Neo4j 5 VIDE (base arrêtée). Exemple avec Docker :
#   docker run --rm -v "$PWD":/import -v neo4j_donnees:/data neo4j:5 \\
#     neo4j-admin database import full neo4j --overwrite-destination \\
#     --nodes=/import/noeuds_entreprises.csv --nodes=/import/noeuds_secteurs.csv --nodes=/import/noeuds_villes.csv \\
#     --nodes=/import/noeuds_etats.csv --relationships=/import/liens_de.csv --relationships=/import/liens_secteur.csv \\
#     --relationships=/import/liens_ville.csv --relationships=/import/liens_aretes.csv
# puis : docker run -p 7474:7474 -p 7687:7687 -v neo4j_donnees:/data -e NEO4J_AUTH=neo4j/motdepasse neo4j:5
neo4j-admin database import full neo4j --overwrite-destination \
  --nodes=noeuds_entreprises.csv --nodes=noeuds_secteurs.csv --nodes=noeuds_villes.csv --nodes=noeuds_etats.csv \
  --relationships=liens_de.csv --relationships=liens_secteur.csv --relationships=liens_ville.csv \
  --relationships=liens_aretes.csv
""")


def tables(p, liste_mois):
    """Tables du graphe (DataFrames) : entreprises, etats, aretes, secteurs, villes."""
    t, noms, ff, villes = contexte(p)
    cols = ["a_" + nom_xml(c) for c in p.colonnes]
    etats, aretes, vus = [], [], set()
    for m in liste_mois:
        a = p.indice_mois(m)
        sect, ville = groupes(p, a)
        for i in np.where(p.dispo[a])[0]:
            vus.add(i)
            ligne = {"id": "%s|%s" % (t[i], m), "entreprise": t[i], "mois": str(m),
                     "date_decision": pd.Timestamp(p.meta["dates_decision"][a]).date(),
                     "poids_indice": float(p.w_idx[a, i]), "secteur": int(sect[i]), "ville": int(ville[i])}
            ligne.update({c: float(v) for c, v in zip(cols, p.X[a, i])})
            etats.append(ligne)
        for i, j, r, w in aretes_du_mois(p, a):
            aretes.append(("%s|%s" % (t[i], m), "%s|%s" % (t[j], m), TYPES[r], w, str(m)))
    ent = pd.DataFrame([{"id": t[i], "ticker": re.sub(r"^[TFK]:", "", t[i]), "nom": str(noms[t[i]]),
                         "radie": bool(t[i][:2] in ("T:", "F:", "K:"))} for i in sorted(vus)])
    return (ent, pd.DataFrame(etats), pd.DataFrame(aretes, columns=["source", "cible", "type", "poids", "mois"]),
            pd.DataFrame([{"id": int(k), "nom": v} for k, v in ff.items()]),
            pd.DataFrame([{"id": int(k), "nom": v} for k, v in villes.items()]))


def ladybug(p, liste_mois):
    """Parquet (source de vérité) → base LadybugDB (Cypher embarqué, sans Java ni serveur), chargée par COPY FROM."""
    import ladybug as lb
    pq_dir = chemin("resultats", "export", "parquet")
    os.makedirs(pq_dir, exist_ok=True)
    ent, et, ar, sec, vil = tables(p, liste_mois)
    acols = [c for c in et.columns if c.startswith("a_")]
    # fichiers dans l'ordre exact des colonnes du schéma (COPY FROM lit les colonnes par position)
    f = lambda n: os.path.join(pq_dir, n + ".parquet")  # noqa: E731
    ent[["id", "ticker", "nom", "radie"]].to_parquet(f("entreprises"), index=False)
    et[["id", "mois", "date_decision", "poids_indice"] + acols].to_parquet(f("etats"), index=False)
    sec.to_parquet(f("secteurs"), index=False)
    vil.to_parquet(f("villes"), index=False)
    et[["id", "entreprise"]].rename(columns={"id": "from", "entreprise": "to"}).to_parquet(f("rel_de"), index=False)
    x = et[et["secteur"] >= 0][["id", "secteur"]].rename(columns={"id": "from", "secteur": "to"})
    x.to_parquet(f("rel_secteur"), index=False)
    x = et[et["ville"] >= 0][["id", "ville"]].rename(columns={"id": "from", "ville": "to"})
    x.to_parquet(f("rel_ville"), index=False)
    for ty in TYPES:
        ar[ar["type"] == ty][["source", "cible", "poids", "mois"]].rename(
            columns={"source": "from", "cible": "to"}).to_parquet(f("rel_" + ty.lower()), index=False)
    base = chemin("resultats", "export", "graphe.lbdb")
    if os.path.exists(base):
        import shutil
        shutil.rmtree(base) if os.path.isdir(base) else os.remove(base)
    db = lb.Database(base)
    c = lb.Connection(db)
    c.execute("CREATE NODE TABLE Entreprise(id STRING PRIMARY KEY, ticker STRING, nom STRING, radie BOOLEAN)")
    c.execute("CREATE NODE TABLE Etat(id STRING PRIMARY KEY, mois STRING, date_decision DATE, poids_indice DOUBLE, "
              + ", ".join("%s DOUBLE" % a for a in acols) + ")")
    c.execute("CREATE NODE TABLE Secteur(id INT64 PRIMARY KEY, nom STRING)")
    c.execute("CREATE NODE TABLE Ville(id INT64 PRIMARY KEY, nom STRING)")
    c.execute("CREATE REL TABLE DE(FROM Etat TO Entreprise)")
    c.execute("CREATE REL TABLE DANS_SECTEUR(FROM Etat TO Secteur)")
    c.execute("CREATE REL TABLE A_SON_SIEGE(FROM Etat TO Ville)")
    for ty in TYPES:
        c.execute("CREATE REL TABLE %s(FROM Etat TO Etat, poids DOUBLE, mois STRING)" % ty)
    for table, fichier in [("Entreprise", "entreprises"), ("Etat", "etats"), ("Secteur", "secteurs"),
                           ("Ville", "villes"), ("DE", "rel_de"), ("DANS_SECTEUR", "rel_secteur"),
                           ("A_SON_SIEGE", "rel_ville")] + [(ty, "rel_" + ty.lower()) for ty in TYPES]:
        c.execute("COPY %s FROM '%s'" % (table, f(fichier)))
    n = c.execute("MATCH (s:Etat) RETURN count(s) AS n").get_as_df()["n"].iloc[0]
    r = c.execute("MATCH ()-[r:%s]->() RETURN count(r) AS n" % "|".join(TYPES)).get_as_df()["n"].iloc[0]
    # actionnaires communs SANS filtre : candidats (20 plus forts par entreprise et par mesure) avec les deux mesures ;
    # le filtre (k, avec ou sans gérants indiciels) se choisit dans la requête Cypher (voir requete_graphe.py)
    from ig.donnees.treize_f import candidats
    p_ac = chemin("donnees", "derive", "actionnaires_paires.parquet")
    pa = pd.read_parquet(p_ac) if os.path.exists(p_ac) else None
    t = np.array(p.meta["tickers"])
    lignes = []
    for m in liste_mois:
        d = candidats(pa, m, np.where(p.dispo[p.indice_mois(m)])[0])
        lignes.append(pd.DataFrame({"from": [f"{t[i]}|{m}" for i in d["i"]], "to": [f"{t[j]}|{m}" for j in d["j"]],
                                    "fcap_tous": d["fcap_tous"].astype(float).values,
                                    "fcap_hors_indiciels": d["fcap_hors_indiciels"].astype(float).values,
                                    "n_communs": d["n_communs"].astype("int64").values, "mois": str(m)}))
    pd.concat(lignes).to_parquet(f("rel_actionnaires_candidats"), index=False)
    c.execute("CREATE REL TABLE ACTIONNAIRES_CANDIDATS(FROM Etat TO Etat, fcap_tous DOUBLE, "
              "fcap_hors_indiciels DOUBLE, n_communs INT64, mois STRING)")
    c.execute("COPY ACTIONNAIRES_CANDIDATS FROM '%s'" % f("rel_actionnaires_candidats"))
    print("LadybugDB : %d mois, %d entreprises, %d états, %d arêtes → %s (Parquet : %s)" % (
        len(liste_mois), len(ent), n, r, base, pq_dir), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("format", choices=["ladybug", "graphml", "neo4j"])
    ap.add_argument("--mois", action="append", help="mois AAAA-MM (répétable) ; défaut : tous les mois autorisés")
    ap.add_argument("--fin", default=None, help="dernier mois exporté (défaut : fin de la validation)")
    a = ap.parse_args()
    global TYPES
    cfg = charger_config()
    p = Panneau(sans=[])
    TYPES = [NOMS_TYPES.get(r, r.upper()) for r in p.meta.get("relations", [])]
    autorises = mois_autorises(p, cfg, a.fin)
    liste = [_mois(m) for m in a.mois] if a.mois else autorises
    hors = [m for m in liste if m not in autorises]
    if hors:
        sys.exit("mois hors période autorisée (verrou du test ou avant %s) : %s" % (
            cfg["periodes"]["premier_mois_attributs"], [str(m) for m in hors]))
    {"graphml": graphml, "neo4j": neo4j, "ladybug": ladybug}[a.format](p, liste)


if __name__ == "__main__":
    main()
