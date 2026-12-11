"""Exporte en JSON les données de la page de vérification (aucune donnée de validation ni de test lue :
uniquement le panneau, les notes de la vérification à une époque et une chaîne d'entraînement de 2018)."""
import json
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ig import chemin  # noqa: E402
from ig.donnees.panneau import Panneau  # noqa: E402
from ig.periodes import periode_du_mois  # noqa: E402
from ig import charger_config  # noqa: E402


def hhi_inverse(poids):
    hhi = float(np.square(poids).sum())
    return float(1.0 / hhi) if np.isfinite(hhi) and hhi > 0 else None


def ecrire_page(out):
    donnees = json.dumps(out, allow_nan=False)
    with open(chemin("resultats", "verification", "donnees_page.json"), "w") as f:
        f.write(donnees)
    gab = open(chemin("resultats", "verification", "gabarit.html"), encoding="utf-8").read()
    assert gab.count("__DONNEES__") == 1, "gabarit.html : balise __DONNEES__ attendue une fois"
    with open(chemin("resultats", "verification", "banc_essai.html"), "w", encoding="utf-8") as f:
        f.write(gab.replace("__DONNEES__", donnees.replace("</", "<\\/")))
    print(len(donnees) // 1024, "Ko ; banc_essai.html régénéré")


def main():
    cfg = charger_config()
    p = Panneau()
    t = np.array(p.meta["tickers"])
    ok = np.isfinite(p.bench)
    # univers et réplication : seulement les mois d'entraînement et de stress (la validation n'est pas montrée)
    per = [periode_du_mois(m + 1, cfg) for m in p.mois]
    garder = [i for i in range(p.M) if per[i] in ("entrainement", "stress", None)]
    neutre = np.nansum(p.w_idx * np.nan_to_num(p.ret), 1)
    univers = [{"mois": str(p.mois[i]), "liste": int(p.n_membres[i]), "dispo": int(p.dispo[i].sum()),
                "sans_cours": int(p.sans_cours[i]), "sans_cap": int(p.sans_cap[i]),
                "poids_max": float(p.w_idx[i].max()), "hhi_inv": hhi_inverse(p.w_idx[i])}
               for i in garder]
    repl = []
    cn = cb = 1.0
    for i in garder:
        if not ok[i]:
            continue
        cn *= 1 + neutre[i]
        cb *= 1 + p.bench[i]
        repl.append({"mois": str(p.mois[i] + 1), "neutre": float(cn), "sp": float(cb), "ecart": float(neutre[i] - p.bench[i])})
    # graphe d'un mois : décembre 2019
    a = p.indice_mois("2019-12")
    dispo = np.where(p.dispo[a])[0]
    top = dispo[np.argsort(-p.w_idx[a, dispo])[:150]]
    sel = set(top.tolist())
    G = nx.Graph()
    for i in top:
        G.add_node(int(i))
    aretes = []
    # voisins [M, N, relations, k] depuis les 12 types d'arêtes (30/11/2026) : la page montre la relation 0
    # (« correlation », panneau_meta.json « relations ») ; l'ancien code supposait [M, N, k] et plantait
    vois = p.voisins[a] if p.voisins.ndim == 3 else p.voisins[a, :, 0]
    pv = p.poids_v[a] if p.poids_v.ndim == 3 else p.poids_v[a, :, 0]
    for i in top:
        for kk, j in enumerate(vois[i]):
            if j >= 0 and int(j) in sel and int(i) != int(j):
                G.add_edge(int(i), int(j))
                aretes.append([int(i), int(j), float(pv[i, kk])])
    # arêtes « même secteur » : une étoile par secteur (affichage), le modèle utilise la moyenne du secteur
    pos = nx.spring_layout(G, seed=3, k=0.35, iterations=200)
    # secteur [M, N, groupes] : groupe 0 = « secteur_ff49 » (panneau_meta.json « groupes »)
    sect = p.secteur[a, :, 0] if p.secteur.ndim == 3 else (p.secteur[a] if p.secteur.ndim == 2 else p.secteur)
    codes = [int(sect[i]) for i in top]
    vals, cnt = np.unique(codes, return_counts=True)
    principaux = [int(v) for v in vals[np.argsort(-cnt)][:3]]
    import zipfile  # noqa: F401
    noeuds = [{"id": int(i), "t": str(t[i]), "x": float(pos[int(i)][0]), "y": float(pos[int(i)][1]),
               "w": float(p.w_idx[a, i]), "s": int(sect[i]), "deg": int(G.degree(int(i)))} for i in top]
    # libellés de secteurs (2 premiers chiffres SIC) à partir d'un membre type
    lib = {}
    for i in top:
        lib.setdefault(int(sect[i]), [])
        if len(lib[int(sect[i])]) < 3:
            lib[int(sect[i])].append(str(t[i]))
    graphe = {"mois": str(p.mois[a]), "noeuds": noeuds, "aretes": aretes, "principaux": principaux,
              "exemples": {str(k): v for k, v in lib.items()}, "n_dispo": int(len(dispo)),
              "n_aretes_corr_total": int((vois[dispo] >= 0).sum()),
              "n_secteurs": int(len(np.unique(sect[dispo])))}
    # corrélation entre sorties d'outils (même mois)
    X = p.X[a][dispo]
    cols = p.colonnes
    C = np.corrcoef(X.T)
    C = np.nan_to_num(C)
    # trace d'environnement et vérification
    tr = dict(np.load(chemin("resultats", "verification", "trace.npz")))
    w_idx_tr = [p.w_idx[int(x)] for x in tr["a"]]
    trace = []
    for k in range(len(tr["a"])):
        w = tr["w"][k]
        wi = w_idx_tr[k]
        actif = wi > 0
        dev = np.abs(w[actif] / max(w.sum(), 1e-12) - wi[actif]).sum() / 2
        trace.append({"mois": str(p.mois[int(tr["a"][k])] + 1), "r": float(tr["r"][k]), "rp": float(tr["rp"][k]),
                      "bench": float(tr["bench"][k]), "frais": float(tr["frais"][k]),
                      "rotation": float(tr["rotation"][k]), "c": float(tr["c"][k]),
                      "lignes": int((w > 0).sum()), "zero": int((actif & (w <= 0)).sum()),
                      "ecart_actif": float(dev)})
    s = np.load(chemin("donnees", "derive", "scores_verif.npz"))
    note_ok = np.isfinite(s["note"]).any(1)
    scoreur = {"premier": str(p.mois[note_ok][0]), "dernier": str(p.mois[note_ok][-1]), "n_mois": int(note_ok.sum()),
               "graines": int(s["brut"].shape[0]),
               "sigma_moy": [{"mois": str(p.mois[i]), "sigma": float(np.nanmean(s["sigma"][i][p.dispo[i]]))}
                             for i in range(p.M) if note_ok[i] and per[i] in ("entrainement", "stress")]}
    hist = json.load(open(chemin("resultats", "verification", "ppo_hist.json")))
    out = {"univers": univers, "replication": repl, "graphe": graphe, "colonnes": cols,
           "corr": np.round(C, 3).tolist(), "trace": trace, "scoreur": scoreur, "ppo": hist,
           "meta": {"rejet": p.meta.get("rejet_couverture"), "source_cap": p.meta.get("source_cap"),
                    "n_entites": int(p.N), "n_attributs": int(p.F)}}
    ecrire_page(out)


if __name__ == "__main__":
    main()
