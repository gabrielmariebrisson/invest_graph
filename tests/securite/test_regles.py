"""Règles de l'utilisateur rendues exécutables : test verrouillé, pas de clé/e-mail, simulation seule, réseau coupé,
journal du test. Aucun gros fichier, aucun panneau réel (panneau synthétique dans tmp_path)."""
import ast
import json
import os
import re
import subprocess

import numpy as np
import pytest

from ig import charger_config
from ig.periodes import periode_du_mois, mois

pytestmark = [pytest.mark.securite, pytest.mark.rapide]

RACINE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAILLE_MAX = 2_000_000
# Ce fichier contient volontairement de FAUSSES clés/adresses (preuves du rouge) : exclu du scan, chemin exact.
FICHIER_DES_PREUVES = "tests/securite/test_regles.py"
EXTENSIONS_TEXTE = {".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".sh", ".toml", ".cfg", ".ini", ".csv", ""}


def fichiers_suivis():
    sortie = subprocess.run(["git", "ls-files"], cwd=RACINE, capture_output=True, text=True, check=True).stdout
    res = []
    for rel in sortie.splitlines():
        p = os.path.join(RACINE, rel)
        if rel != FICHIER_DES_PREUVES and os.path.isfile(p) and os.path.splitext(rel)[1].lower() in EXTENSIONS_TEXTE \
                and os.path.getsize(p) <= TAILLE_MAX:
            res.append(rel)
    return res


def lire(rel):
    with open(os.path.join(RACINE, rel), encoding="utf-8", errors="ignore") as f:
        return f.read()


# --- 2. clés d'API -------------------------------------------------------------------------------------------------
MOTIFS_CLES = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"""(?i)\b\w*(?:api_?key|token|secret|passwd|password)\w*\s*[=:]\s*["'][A-Za-z0-9+/_\-]{32,}={0,2}["']"""),
    re.compile(r"""(?i)api_key\s*=\s*["'][^"'\s]{8,}["']"""),
]
# Exceptions explicites : (fragment de chemin, motif de texte) pour faux positifs légitimes (hash, empreinte).
EXCEPTIONS_CLES = []


def chercher_cles(texte):
    trouves = []
    for m in MOTIFS_CLES:
        trouves += [x.group(0) for x in m.finditer(texte)]
    return trouves


def test_detecteur_de_cles_rouge_d_abord(tmp_path):
    faux = tmp_path / "faux.py"
    faux.write_text('api_key = "abcdef123456"\nTOKEN = "' + "a1b2c3d4" * 5 + '"\nx = "sk-ant-api03-FAUXFAUXFAUX"\n')
    assert len(chercher_cles(faux.read_text())) >= 3
    assert chercher_cles('empreinte = "' + "ab" * 32 + '"\nsha = "deadbeef"') == []


def test_aucune_cle_dans_le_code_suivi():
    fautifs = []
    for rel in fichiers_suivis():
        for t in chercher_cles(lire(rel)):
            if not any(frag in rel and exc in t for frag, exc in EXCEPTIONS_CLES):
                fautifs.append(rel)  # jamais le contenu de la clé
    assert not fautifs, "clé possible dans : %s" % sorted(set(fautifs))


def test_config_utilisateur_non_suivie():
    suivis = subprocess.run(["git", "ls-files"], cwd=RACINE, capture_output=True, text=True).stdout
    assert ".config/invest_graphe" not in suivis
    assert not re.search(r"(^|/)\.env$", suivis, re.M)


# --- 3. e-mails ----------------------------------------------------------------------------------------------------
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+\.[A-Za-z]{2,}")
EMAILS_OK = {"noreply@anthropic.com"}
DOMAINES_FICTIFS = ("@invest-graphe.invalid", "@example.com", "@example.org")  # user-agent SEC factice, exemples


def emails(texte):
    return [e for e in EMAIL.findall(texte) if e.lower() not in EMAILS_OK and not e.lower().endswith(DOMAINES_FICTIFS)]


def test_detecteur_email():
    assert emails("contact: jean.dupont@gmail.com") == ["jean.dupont@gmail.com"]
    assert emails("Co-Authored-By: Claude <noreply@anthropic.com>") == []
    assert emails("@decorateur et x@y") == []


def test_aucun_email_dans_le_code_suivi():
    fautifs = sorted({rel for rel in fichiers_suivis() if emails(lire(rel))})
    assert not fautifs, "adresse e-mail dans : %s" % fautifs


# --- 4. simulation uniquement --------------------------------------------------------------------------------------
COURTIERS = {"alpaca", "alpaca_trade_api", "ib_insync", "ibapi", "ccxt", "ib_async", "robin_stocks", "tda", "oandapyv20",
             "binance", "kucoin", "krakenex", "ccxt_pro", "trading212", "degiro_connector", "saxo_openapi"}
NOMS_ORDRES = {"place_order", "submit_order", "send_order", "create_order", "placeorder"}


def violations_courtier(source):
    res = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Import):
            res += [a.name for a in n.names if a.name.split(".")[0].lower() in COURTIERS]
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0].lower() in COURTIERS:
            res.append(n.module)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.lower() in NOMS_ORDRES:
            res.append("def " + n.name)
        elif isinstance(n, ast.Attribute) and n.attr.lower() in NOMS_ORDRES:
            res.append("appel ." + n.attr)
    return res


def test_detecteur_courtier():
    assert violations_courtier("import ccxt\nfrom alpaca.trading import X\ndef place_order(): pass")
    assert violations_courtier("import numpy\ndef ordre_simule(): pass") == []


def test_aucun_courtier_dans_ig_et_scripts():
    fautifs = {}
    for rel in fichiers_suivis():
        if rel.endswith(".py") and rel.split("/")[0] in ("ig", "scripts"):
            try:
                v = violations_courtier(lire(rel))
            except SyntaxError:
                continue
            if v:
                fautifs[rel] = v
    assert not fautifs, fautifs


# --- 5. réseau coupé -----------------------------------------------------------------------------------------------
def test_reseau_coupe_par_fixture_autouse():
    import socket
    with pytest.raises(RuntimeError, match="réseau interdit"):
        socket.create_connection(("example.com", 80), timeout=1)
    s = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="réseau interdit"):
            s.connect(("127.0.0.1", 9))
    finally:
        s.close()


# --- 6. journal de la période de test ------------------------------------------------------------------------------
def test_journal_test_lignes_valides():
    p = os.path.join(RACINE, "resultats", "journal_test.jsonl")
    if not os.path.exists(p):
        pytest.skip("pas de journal")
    manque = []
    with open(p, encoding="utf-8") as f:
        for i, ligne in enumerate(f, 1):
            if not ligne.strip():
                continue
            try:
                d = json.loads(ligne)
            except ValueError:
                manque.append((i, "JSON invalide"))
                continue
            absents = [k for k in ("script", "usage", "decision") if not isinstance(d, dict) or not d.get(k)]
            if absents:
                manque.append((i, absents))
    assert not manque, "lignes non conformes : %s" % manque


# --- 1. période de test verrouillée --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cfg_reel():
    return charger_config()


def test_tout_mois_depuis_2023_01_est_test(cfg_reel):
    assert cfg_reel["periodes"]["test"][0] == "2023-01"
    for m in mois("2023-01"), mois("2023-02"), mois("2024-06"), mois("2030-12"):
        assert periode_du_mois(m, cfg_reel) == "test"
    assert periode_du_mois("2022-12", cfg_reel) == "validation"
    assert periode_du_mois("2020-12", cfg_reel) == "entrainement"
    assert periode_du_mois("2020-03", cfg_reel) == "stress"
    assert periode_du_mois("2005-01", cfg_reel) is None


def test_verrou_lecture(cfg_reel):
    from ig.periodes import verifier_lecture
    verifier_lecture("2022-12", cfg_reel)
    with pytest.raises(PermissionError):
        verifier_lecture("2023-01", cfg_reel)


@pytest.fixture
def panneau_2019_2024(panneau_synth):
    return panneau_synth(M=72, N=12, F=3, debut="2019-01")  # 2019-01 -> 2024-12


def test_mois_entrainement_jamais_validation_ni_test(panneau_2019_2024, cfg_reel):
    p = panneau_2019_2024
    assert str(p.mois[0]) == "2019-01" and str(p.mois[-1]) == "2024-12"
    cfg = charger_config(scoreur={"fenetre_mois": 48})
    from ig.scoreur import mois_entrainement
    vus = 0
    for a in range(p.M):
        for b in mois_entrainement(p, a, cfg):
            vus += 1
            assert b < a
            assert periode_du_mois(p.mois[b] + 1, cfg) == "entrainement"
            assert (p.mois[b] + 1) <= mois("2020-12")
    assert vus > 0
    assert mois_entrainement(p, 0, cfg) == []  # cas limite : aucun passé


def test_departs_ppo_jamais_validation_ni_test(panneau_2019_2024, cfg_reel):
    from ig.ppo import departs_possibles
    p = panneau_2019_2024
    note = np.zeros((p.M, p.dispo.shape[1]))
    D = departs_possibles(p, cfg_reel, note)
    assert D
    for a in D:
        assert periode_du_mois(p.mois[a] + 1, cfg_reel) == "entrainement"
        assert p.mois[a] + 1 <= mois("2020-12")
    # cas limite : notes toutes NaN -> aucun départ
    assert departs_possibles(p, cfg_reel, np.full(note.shape, np.nan)) == []
