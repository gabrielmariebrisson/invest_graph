"""Client Fino1-8B local (Ollama), pour la lecture des textes SEC (T-11, plan/04 §1.3, DEC-48).

- modèle : hf.co/mradermacher/Fino1-8B-i1-GGUF:i1-Q4_K_S (4,7 Go), servi par `ollama serve` (http://localhost:11434) ;
- sortie contrainte par un schéma JSON (format Ollama), température 0, graine fixe : réponses reproductibles ;
- cache : donnees/derive/fino1_cache.jsonl, une ligne par (tâche, version du prompt, clé) ; jamais deux appels identiques ;
- citation vérifiée (DEC-48) : toute valeur extraite doit s'accompagner d'une citation trouvée MOT POUR MOT dans le texte
  fourni (espaces et casse normalisés) ; sinon la valeur est rejetée (`verifier`).
Fino1 n'est pas réentraîné ; aucune donnée de rendement ne lui est montrée.
"""
import hashlib
import json
import os
import re
import time

import requests

from ig import chemin

MODELE = os.environ.get("FINO1_MODELE", "fino1-8b")   # GGUF mradermacher/Fino1-8B-i1-GGUF i1-Q4_K_S, sha256 e1d79d1d…
URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CACHE = chemin("donnees", "derive", "fino1_cache.jsonl")
_cache = None


def _charger_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(CACHE):
            with open(CACHE) as f:
                for ligne in f:
                    try:
                        d = json.loads(ligne)
                        _cache[d["k"]] = d["r"]
                    except (ValueError, KeyError):
                        continue
    return _cache


def cle(tache, version, *parts):
    return hashlib.sha1(json.dumps([tache, version, MODELE, *parts]).encode()).hexdigest()


def demander(tache, version, cle_parts, prompt, schema, num_ctx=4096, max_tokens=400, systeme=None):
    """Réponse JSON (dict) de Fino1, depuis le cache si possible ; None si sortie hors schéma après 2 essais."""
    c = _charger_cache()
    k = cle(tache, version, *cle_parts)
    if k in c:
        return c[k]
    r = None
    for essai in range(2):
        try:
            rep = requests.post(URL + "/api/generate", timeout=600, json={
                "model": MODELE, "prompt": prompt, "system": systeme or "", "format": schema, "stream": False,
                "options": {"temperature": 0, "seed": 7 + essai, "num_ctx": num_ctx, "num_predict": max_tokens}})
            rep.raise_for_status()
            r = json.loads(rep.json()["response"])
            break
        except (ValueError, KeyError, requests.RequestException):
            time.sleep(2)
    c[k] = r
    with open(CACHE, "a") as f:
        f.write(json.dumps({"k": k, "t": tache, "v": version, "p": list(map(str, cle_parts)), "r": r}) + "\n")
    return r


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w$%.,]+", " ", str(s or "").lower())).strip()


def verifier(citation, texte, mini=12):
    """La citation figure-t-elle mot pour mot dans le texte (ponctuation, espaces et casse normalisés) ?"""
    c = _norm(citation)
    return len(c) >= mini and c in _norm(texte)


def disponible():
    try:
        tags = requests.get(URL + "/api/tags", timeout=5).json().get("models", [])
        return any(m.get("name", "").startswith(MODELE) or m.get("model", "") == MODELE for m in tags)
    except requests.RequestException:
        return False
