# invest_graphe — preuve de concept

Prototype de recherche qui représente les sociétés du S&P 500 et leurs relations sous forme de graphe temporel, puis
étudie des stratégies de portefeuille simulées à partir de signaux appris. Le code comprend notamment un scoreur
supervisé avec encodeur de graphe et des politiques PPO.

**C'est un projet expérimental : il ne donne pas de conseil financier et n'envoie aucun ordre réel.**

## Contenu

- `ig/` : modèles, environnement de portefeuille et modules de données.
- `scripts/` : reconstruction des données, entraînement, évaluations et exports.
- `tests/` : tests unitaires, régressions et intégration sur données synthétiques.
- `config.yaml` : paramètres de l'expérience et chemins des données.
- `sources_donnees_manquantes.md` : pistes et couverture des sources de données étudiées.

Les périodes configurées sont l'entraînement jusqu'à décembre 2020, la validation 2021–2022 et le test à partir de
2023. La période de test est protégée par le code du projet ; ne modifie pas ces bornes pour comparer des variantes.

## Démarrage rapide : voir un résultat

1. Décompresser `invest_graphe-poc.zip`.
2. Ouvrir le [rapport HTML fourni](./resultats/verification/ppo_variantes.html) dans un navigateur (double-clic sur le
   fichier extrait, ou sur macOS : `open resultats/verification/ppo_variantes.html`).

Ce rapport HTML autonome est inclus dans l'archive. Il présente des résultats déjà calculés pour les variantes PPO;
l'ouvrir ne lance pas un nouvel entraînement. Il n'a besoin ni de Python ni des jeux de données.

## Entrées, étapes et sorties du pipeline

| Étape | Entrées principales | Commande / code | Sorties principales |
|---|---|---|---|
| Paramètres | Périodes, sources et réglages | `config.yaml` | Configuration lue par `ig/` et `scripts/` |
| Données sources | Données SEC, cours et autres sources | `donnees/brut/` (non inclus dans l'archive) | Sources brutes locales |
| Reconstruction | Sources brutes + tables dérivées | `sh scripts/chaine_reconstruction.sh --depuis-permno` | `donnees/derive/panneau.npz`, métadonnées, contrôles et journaux |
| Entraînement et évaluation | Panneau reconstruit avec verdict OK | `sh scripts/entrainer_modeles.sh` | Notes du scoreur, évaluations, poids PPO et journaux |
| Exports HTML | Panneau et résultats d'évaluation | `scripts/exporter_explorateur.py`, `scripts/exporter_ppo_variantes.py`, `scripts/exporter_performances.py` | Pages sous `resultats/verification/` |

Le parcours d'une donnée est : **sources brutes → panneau mensuel → scoreur → portefeuille simulé → évaluation et
exports HTML**. Le code se trouve principalement dans `ig/donnees/` (construction du panneau), `ig/scoreur.py`
(scoreur), `ig/ppo.py` et `ig/ppo_reduit.py` (gestionnaires PPO), et `ig/env.py` (simulation).

### Où trouver les données reconstruites ?

Le panneau principal et les tables intermédiaires sont écrits dans `donnees/derive/` :

- `panneau.npz` : panneau mensuel consommé par le scoreur et les politiques (attributs, disponibilités, rendements,
  liens et poids, entre autres).
- `panneau_meta.json` : noms des mois, tickers, colonnes et métadonnées nécessaires pour interpréter le panneau.
- `panneau_brut.npz` : valeurs des attributs avant leur transformation en rangs.
- `univers_symboles.parquet`, `sec_faits.parquet`, `entetes.parquet` et `sorties_index.csv` : exemples de tables
  intermédiaires utilisées pour construire le panneau.

Les autres sorties reconstruites ou exportées se trouvent à ces endroits :

- `resultats/export/graphe.lbdb` et `resultats/export/parquet/` : base de graphe et tables Parquet pour les requêtes.
  La base se consulte avec `scripts/requete_graphe.py`.
- `resultats/verification/explorateur.html` et `resultats/verification/explorateur_mois/` : visualisation HTML
  autonome et données mensuelles chargées par celle-ci.
- `resultats/journaux/` : journaux d'étapes et verdict de reconstruction; ce ne sont pas les données elles-mêmes.

**État de cette copie :** le dossier `donnees/` n'est pas présent, donc le panneau `panneau.npz` et les sources brutes
ne sont pas disponibles ici. Les exports du graphe et de l'explorateur mentionnés ci-dessus sont présents dans
`resultats/`. Ils permettent de consulter ou d'interroger les données exportées, mais ne remplacent pas le panneau
complet nécessaire pour relancer le pipeline ou l'entraînement.

Pour lire les journaux : `resultats/journaux/chaine_*.log` résume la reconstruction; les journaux détaillés de chaque
étape sont dans le même dossier. Le verdict est dans `resultats/journaux/verdict_chaine.txt`. Les données calculées
sont dans `donnees/derive/`; les rapports, tableaux et pages sont dans `resultats/verification/`.

### Les autres pages HTML

- `resultats/verification/ppo_variantes.html` : rapport autonome fourni dans l'archive; comparaison de variantes PPO.
- `resultats/verification/explorateur.html` : explorateur interactif du graphe, avec données mensuelles dans le dossier
  voisin `resultats/verification/explorateur_mois/`. Ces données sont volumineuses et ne sont pas incluses dans l'archive
  légère.
- `resultats/verification/performances.html` : rapport des performances, généré par
  `python scripts/exporter_performances.py` quand ses fichiers CSV d'entrée sont présents. Il n'est pas fourni comme résultat
  pré-calculé dans cette archive.

- `resultats/verification/observation_ppo.html` : résumé des entrées et décisions du PPO v2; l'ancien schéma du PPO
  GNN complet est conservé dans une section repliée clairement marquée comme historique.
- `resultats/verification/banc_essai.html` et les rapports de données manquantes : pages de diagnostic, pas
  l'interface d'entraînement.

`resultats/verification/gabarit.html` et `explorateur_gabarit.html` sont des modèles utilisés par les scripts
`exporter_verification.py` et `exporter_explorateur.py`. Ils contiennent le marqueur `__DONNEES__` et ne sont pas des
pages à ouvrir directement; il faut consulter les pages générées `banc_essai.html` et `explorateur.html`.

## Lancer le pipeline complet

**L'archive légère ne suffit pas pour entraîner le modèle.** Elle exclut les données de `donnees/` et ne contient pas
un environnement Python complet. Pour lancer la chaîne, il faut d'abord une copie des données sources attendues sous
`donnees/brut/`, les données dérivées requises et l'environnement avec les dépendances installées. Dans la copie
actuelle, `donnees/` est absent : les entrées et le panneau reconstruit doivent être récupérés ou recréés avant de
lancer le pipeline.

Depuis la racine du projet, crée un environnement et installe les dépendances listées dans `requirements.txt` :

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Une fois ces prérequis présents, lancer depuis la racine du projet :

```sh
sh scripts/chaine_reconstruction.sh --depuis-permno
```

Cette chaîne reconstruit le panneau, exécute les vérifications, tests et contrôles, puis produit les exports du graphe,
de l'explorateur et du rapport de données manquantes. La variante `--depuis-sec` ré-extrait aussi les comptes SEC et
les en-têtes; elle est à réserver aux mises à jour correspondantes. La chaîne attend un environnement dans `.venv/`
et peut être longue.

Après un verdict de reconstruction `OK`, l'entraînement se lance séparément :

```sh
sh scripts/entrainer_modeles.sh
```

Ce script refuse de démarrer si le verdict est absent, en échec ou antérieur au panneau. Il écrit ses journaux dans
`resultats/journaux/` et ses scores dans `donnees/derive/`. Le script de validation 2021–2022 ne doit pas être relancé :
cette période a déjà été lue une fois et le code refuse une seconde lecture.

## Tester le code sans les données réelles

Avec un environnement Python configuré et les dépendances du projet installées :

```sh
.venv/bin/python -m pytest -m rapide
```

Les tests marqués `rapide` sont conçus pour s'exécuter sur des cas légers. Ils ne remplacent pas une reconstruction du
panneau ni une évaluation du modèle avec les données réelles.

`requirements.txt` rassemble les dépendances du code, des scripts et des tests. Les versions ne sont pas verrouillées :
les installations à des dates différentes peuvent donc produire des environnements différents. La page HTML incluse se
consulte sans dépendances Python.

## Pages web et sources

Les URL ci-dessous sont les pages de référence identifiées dans le code et la recherche de sources. Les pistes gratuites
et leurs limites sont détaillées dans [sources_donnees_manquantes.md](./sources_donnees_manquantes.md). La disponibilité
des archives, leurs conditions d'accès et leur couverture peuvent évoluer; les pistes signalées comme à vérifier n'ont
pas été validées comme sources complètes.

### Sources utilisées ou référencées par le projet

| Source | Page |
|---|---|
| Yahoo Finance — cours | <https://finance.yahoo.com> |
| SEC EDGAR — documentation API et comptes XBRL | <https://www.sec.gov/edgar/sec-api-documentation> |
| SEC — jeux de données Form 13F | <https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets> |
| SEC EDGAR — recherche de dépôts | <https://www.sec.gov/edgar/search/> |
| SEC — notes des états financiers | <https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets> |
| SEC — données Fails-to-Deliver | <https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data> |
| SEC — formulaires d'initiés 3, 4 et 5 | <https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets> |
| FINRA — données de marché | <https://www.finra.org/finra-data> |
| FRED — séries macroéconomiques | <https://fred.stlouisfed.org> |
| Open Source Asset Pricing | <https://www.openassetpricing.com> |
| Hoberg-Phillips Data Library | <https://hobergphillips.tuck.dartmouth.edu> |
| Hoberg, Fresard & Phillips — données VTNIC | <https://faculty.marshall.usc.edu/Gerard-Hoberg/FresardHobergPhillipsDataSite/> |
| KPSS — données sur l'innovation technologique | <https://github.com/KPSS2017/Technological-Innovation-Resource-Allocation-and-Growth-Extended-Data> |
| SRAF — données Loughran-McDonald | <https://sraf.nd.edu> |
| BLS — prix à la production | <https://www.bls.gov/ppi/> |
| BLS — emploi et salaires QCEW | <https://www.bls.gov/cew/downloadable-data-files.htm> |
| CFTC — rapports Commitment of Traders | <https://www.cftc.gov/MarketReports/CommitmentsofTraders/> |
| fja05680 — historique des constituants du S&P 500 | <https://github.com/fja05680/sp500> |
| CRSP / Backus-Conlon-Sinkinson — données de réplication | <https://doi.org/10.7910/DVN/ZRH3EU> |
| EDGAR-CORPUS — corpus de rapports 10-K | <https://huggingface.co/datasets/eloukas/edgar-corpus> |
| FNSPID — articles financiers | <https://huggingface.co/datasets/Zihan1004/FNSPID> |
| Jay Ritter — données d'IPO | <https://site.warrington.ufl.edu/ritter/ipo-data/> |

### Autres pages web étudiées pour compléter les données

| Sujet | Pages |
|---|---|
| Cours et sociétés radiées | [Nasdaq Data Link WIKI/PRICES](https://data.nasdaq.com/databases/WIKIP) · [Tiingo EOD](https://api.tiingo.com/documentation/end-of-day) · [Financial Modeling Prep](https://site.financialmodelingprep.com/how-to/how-to-handle-delisted-companies-and-historical-symbols-with-a-free-api) · [Stooq](https://stooq.com/db/h/) · [historicaldata.net](https://historicaldata.net/stocks.html) |
| SEC, sociétés et dépôts | [API XBRL SEC](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [submissions JSON](https://data.sec.gov/submissions/CIK##########.json) · [archives des données d'états financiers SEC](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets-archive) · [notes des états financiers — page de recherche](https://www.sec.gov/data-research/financial-statement-notes-data-sets) · [recherche plein texte EDGAR](https://efts.sec.gov/LATEST/search-index?q=) · [archives complètes EDGAR](https://www.sec.gov/Archives/edgar/full-index/) |
| S&P 500 | [Historique Wikipedia](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) |
| Banques et rapports réglementaires | [FDIC BankFind API](https://api.fdic.gov/banks/docs/) · [FFIEC Call Reports](https://cdr.ffiec.gov/public/pws/downloadbulkdata.aspx) |
| Réseaux d'entreprises | [Schwenkler](http://www.gustavo-schwenkler.com) · [article ESRB](https://www.esrb.europa.eu/pub/pdf/wp/esrb.wp108~40756dc3b5.en.pdf) · [Hoberg-Phillips](https://hobergphillips.tuck.dartmouth.edu) |
| Contrats fédéraux | [USAspending Award Data Archive](https://www.usaspending.gov/download_center/award_data_archive) · [FPDS-NG](https://www.fpds.gov/fpdsng_cms/index.php/en/reports.html) |
| Indicateurs macroéconomiques | [FMI Historical WEO](https://www.imf.org/external/pubs/ft/weo/data/weohistorical.xlsx) · [FAQ WEO](https://www.imf.org/en/Publications/WEO/frequently-asked-questions) |
| Âge des entreprises | [Fichier IPO-age de Ritter](https://site.warrington.ufl.edu/ritter/files/IPO-age.xlsx) · [Wikidata Query Service](https://query.wikidata.org) |
| Ventes à découvert et presse | [Archives FINRA Short Interest](https://otce.finra.org/otce/EquityShortInterest/staticArchives) · [GDELT](https://www.gdeltproject.org/data.html) |
| Fonds | [SEC Form N-PORT Data Sets](https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets) |
| Sources commerciales payantes mentionnées | Compustat, Compustat Segments, CRSP, Norgate, EODHD, FinzData, FirstRate et I/B/E/S; aucun lien d'achat n'est recommandé ici. |

## Données et résultats locaux

`donnees/` contient normalement les sources brutes et les fichiers reconstruits, notamment le panneau sous
`donnees/derive/`. `resultats/` contient les modèles entraînés, les exports, les journaux et les rapports. Ces
répertoires de travail ne sont pas inclus dans l'archive légère.

Dans la copie actuelle, `donnees/` est absent : les sources brutes et le panneau complet doivent être récupérés ou
reconstruits avant de relancer le pipeline. Les exports graphiques et pages HTML présents sous `resultats/` restent
consultables, mais ne suffisent pas à reconstruire ou réentraîner le modèle.

## Préparer une archive légère

Depuis la racine de ce dossier, cette commande crée une archive contenant le code, la configuration, les tests, la
documentation des sources web et un exemple de rapport HTML autonome, sans les jeux de données ni les autres résultats :

```sh
zip -r -FS invest_graphe-poc.zip README.md requirements.txt sources_donnees_manquantes.md .gitignore config.yaml pytest.ini ig scripts tests \
  resultats/verification/ppo_variantes.html \
  -x '*/__pycache__/*' '*.pyc' 'scripts/rev_repli_notes/*' 'scripts/telecharger_form4_brut.py'
```

Avant de l'envoyer, vérifie le contenu de l'archive et sa taille. Le fichier `.gitignore` ne suffit pas à lui seul pour
un envoi par copie de dossier ou par archive : il ne supprime ni ne masque les données déjà présentes sur le disque.

## Éléments à garder hors de l'envoi

- `donnees/` : sources téléchargées, jeux dérivés, panneaux et sauvegardes.
- `resultats/` : poids de modèles, exports, journaux et sorties d'expériences.
- `.pytest_cache/`, `__pycache__/`, `*.pyc` et `.DS_Store` : fichiers générés ou propres à la machine.
- `scripts/rev_repli_notes/` et `scripts/telecharger_form4_brut.py` : scripts avec des chemins temporaires ou un point
  de montage de disque propre à cette machine.

