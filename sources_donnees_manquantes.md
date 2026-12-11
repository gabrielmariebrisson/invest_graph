# Sources gratuites pour combler les données manquantes (invest_graphe, 2009-2023)

Recherche du 29/11/2026, à partir de `plan_donnees_manquantes`.
Légende : **[OFFICIEL]** = organisme public ou régulateur ; **[ACADÉMIQUE]** = base d'universitaires, gratuite ; **[PRIVÉ GRATUIT]** = société privée, version gratuite limitée.
« À vérifier » = la recherche n'a pas confirmé la couverture exacte.

---

## 1. Cours des sociétés rachetées 2009-2015 et derniers mois 2018-2019 (action P1, ≈ 3 500 membres-mois)

Aucune source officielle gratuite ne publie de cours boursiers. Les pistes gratuites :

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| Nasdaq Data Link – WIKI/PRICES (ex-Quandl) | PRIVÉ GRATUIT | Cours journaliers, dividendes et splits d'≈ 3 000 sociétés US, **y compris des radiées** ; figé en avril 2018. Couvrirait une partie des rachats 2009-2015 (EMC, Broadcom, DirecTV…). Téléchargement avec un compte gratuit ; disponibilité actuelle à vérifier. | https://data.nasdaq.com/databases/WIKIP |
| Tiingo (API EOD) | PRIVÉ GRATUIT | Cours journaliers depuis 1962 ; la liste `supported_tickers.zip` donne les dates de début/fin par symbole, ce qui permet de repérer les radiés. Version gratuite ≈ 500 symboles/mois. Présence des radiés à vérifier avec un symbole test (ex. EMC). | https://api.tiingo.com/documentation/end-of-day |
| Financial Modeling Prep – Delisted Companies | PRIVÉ GRATUIT | Liste des sociétés radiées accessible en version gratuite ; cours historiques limités en nombre d'appels/jour. | https://site.financialmodelingprep.com/how-to/how-to-handle-delisted-companies-and-historical-symbols-with-a-free-api |
| Stooq (bases zippées) | PRIVÉ GRATUIT | ≈ 12 000 titres en CSV journaliers, parfois 30 ans d'historique. Présence des radiés non confirmée. | https://stooq.com/db/h/ |
| historicaldata.net | PRIVÉ (échantillon gratuit) | Barres journalières depuis 2003 avec ≈ 15 500 symboles radiés ; seul un échantillon est gratuit. Sépare les symboles réutilisés (utile pour FOXA, ARNC, NE). | https://historicaldata.net/stocks.html |

Les autres bases qui couvrent les radiés sont payantes (CRSP, Norgate, EODHD, FinzData, FirstRate).

## 2. « Capitalisation impossible » et « cours pas encore validé » (action A6)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| SEC EDGAR – API XBRL `companyfacts` / `frames` | OFFICIEL | Nombre d'actions (`dei:EntityCommonStockSharesOutstanding`, `CommonStockSharesOutstanding`) par société et par date, pour WestRock, Frontier, KDP… | https://www.sec.gov/search-filings/edgar-application-programming-interfaces |
| SEC EDGAR – `submissions` JSON | OFFICIEL | Anciens noms (`formerNames`), symboles et bourses d'un CIK : sert à démêler les homonymes / symboles réutilisés (FOXA, ARNC, NE) et à corriger les noms faux (A7 : CB-201601 = Chubb). | https://data.sec.gov/submissions/CIK##########.json |
| Wikipedia – List of S&P 500 companies (section « Selected changes ») | collaboratif | Dates d'entrée/sortie de l'indice et noms des sociétés retirées (contrôle des noms, A7). | https://en.wikipedia.org/wiki/List_of_S%26P_500_companies |

## 3. Comptes détaillés, engagements, dette, segments (D5, P2 partiel)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| SEC – Financial Statement **and Notes** Data Sets | OFFICIEL | Tous les faits XBRL des états financiers **et des notes**, y compris le texte brut des « text blocks » (table TXT) : obligations contractuelles, échéancier de la dette, lignes de crédit, dette à taux variable, ventilation géographique, segments. Fichiers trimestriels depuis 2009. Bonne entrée pour `engagements_achat_ca`, `credit_disponible_actifs`, `part_dette_taux_variable`, `dette_a_refinancer_24m`. | https://www.sec.gov/data-research/financial-statement-notes-data-sets |
| SEC – Financial Statement Data Sets (version légère) | OFFICIEL | Uniquement les états financiers principaux (≈ 10× plus petit). | https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets-archive |
| SEC EDGAR Full-Text Search | OFFICIEL | Recherche plein texte dans tous les dépôts depuis 2001 : « sole source supplier », noms de clients, banques des accords de crédit (exhibits 10.x). Complément de D1/D5. | https://efts.sec.gov/LATEST/search-index?q= (interface : https://www.sec.gov/edgar/search/) |

Pour les comptes **avant 2009-2010** (avant le XBRL), il n'existe pas de base structurée gratuite : il faut lire les 10-K/10-Q bruts d'EDGAR (gratuit, `https://www.sec.gov/Archives/edgar/full-index/`) ou passer par Compustat (payant).

## 4. Banques : dépôts, et Signature Bank (pas de CIK)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| FDIC BankFind Suite API | OFFICIEL | Plus de 1 100 variables trimestrielles des Call Reports (dépôts, actifs, titres, pertes latentes…) pour chaque banque assurée. Donne les comptes de **Signature Bank**, qui déposait auprès de la FDIC et non de la SEC. | https://api.fdic.gov/banks/docs/ |
| FFIEC Central Data Repository (Call Reports en masse) | OFFICIEL | Call Reports trimestriels complets en fichiers tabulés ou XBRL. Pour `depots_actifs` et `pertes_latentes_fonds_propres` au niveau des filiales bancaires. | https://cdr.ffiec.gov/public/pws/downloadbulkdata.aspx |

## 5. Liens clients / fournisseurs avant 2009 et réseau (D1, P2)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| Schwenkler & Zheng – « The Network of Firms Implied by the News » | ACADÉMIQUE | Réseaux mensuels de sociétés tirés de la presse (relations bancaires, crédit, fusions, concurrence). Téléchargeable sur le site de l'auteur ; la séparation des liens clients/concurrents est à vérifier. Alternative partielle à la co-mention FNSPID. | http://www.gustavo-schwenkler.com (article : https://www.esrb.europa.eu/pub/pdf/wp/esrb.wp108~40756dc3b5.en.pdf) |
| Hoberg-Phillips Data Library | ACADÉMIQUE | TNIC, VTNIC (vertical = amont/aval), fluidité ; désormais **1989-2023**, et ETNIC (version par plongements, préliminaire). Vérifier si vous avez la dernière version. | https://hobergphillips.tuck.dartmouth.edu |

Les liens Cohen-Frazzini viennent de Compustat Segments : pas de version gratuite trouvée.

## 6. Dirigeants communs avant 2008 (E1)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| SEC – Insider Transactions Data Sets (Forms 3/4/5) | OFFICIEL | Formulaires 3/4/5 structurés, trimestriels, à partir de **2006 T3**. | https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets |
| SEC EDGAR – index complets (`full-index`) | OFFICIEL | Formulaires 4 bruts de 2003-2005 (déposés en XML depuis mi-2003) : à télécharger et lire vous-mêmes. | https://www.sec.gov/Archives/edgar/full-index/ |

## 7. Contrats fédéraux avant l'exercice 2008 (E2)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| USAspending – Award Data Archive | OFFICIEL | Fichiers `Contracts_Full` par agence et exercice ; l'année de début est à vérifier dans la liste. | https://www.usaspending.gov/download_center/award_data_archive |
| FPDS-NG – archives XML / ATOM | OFFICIEL | Tous les contrats d'une agence par trimestre (documentation des archives FY04-FY05). | https://www.fpds.gov/fpdsng_cms/index.php/en/reports.html |

## 8. Régions 1999-2006 (E3)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| FMI – Historical WEO Forecasts Database (`WEOhistorical.xlsx`) | OFFICIEL | Prévisions passées du WEO depuis avril 1990 pour les grands indicateurs (millésimes successifs, sans biais de révision). Depuis octobre 2025, le WEO passe par le portail IMF Data : le lien direct a peut-être changé. | https://www.imf.org/external/pubs/ft/weo/data/weohistorical.xlsx (FAQ : https://www.imf.org/en/Publications/WEO/frequently-asked-questions) |

## 9. Âge de l'entreprise / IPO (age_entreprise, mois_depuis_ipo)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| Field-Ritter – dates de fondation | ACADÉMIQUE | Date de fondation des IPO US 1975-2025 (mise à jour janvier 2026). Vérifiez que vous avez la dernière version. | https://site.warrington.ufl.edu/ritter/files/IPO-age.xlsx |
| Wikidata (propriété P571 « date de fondation ») | collaboratif ouvert | Date de fondation des sociétés **non couvertes par Ritter** (entrées en bourse avant 1975 : GE, IBM, Coca-Cola…), requête SPARQL par CIK (P5531) ou symbole. | https://query.wikidata.org |

## 10. Ventes à découvert avant 2018 (vad_part_capital, jours_couverture_vad)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| FINRA – Equity Short Interest (archives texte) | OFFICIEL | Short interest bimensuel ; l'historique en ligne semble commencer vers 2018 (ce qui confirme votre diagnostic). Période des archives à vérifier sur la page. | https://otce.finra.org/otce/EquityShortInterest/staticArchives |
| SEC – Fails-to-Deliver Data | OFFICIEL | Défauts de livraison par titre depuis 2004 : un indicateur de pression vendeuse (pas le short interest lui-même). | https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data |
| Open Source Asset Pricing (déjà intégré) | ACADÉMIQUE | Le signal `ShortInterest` existe déjà dans vos colonnes OSAP pour 2009-2017. | https://www.openassetpricing.com |

## 11. Presse après 2024-01 (co_mentions, articles_1m)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| GDELT Project | ouvert (gratuit) | Articles de presse mondiaux indexés toutes les 15 minutes depuis 2015 (GKG : organisations citées ensemble). Peut prolonger FNSPID après 2024, et le compléter à partir de 2015. | https://www.gdeltproject.org/data.html |

## 12. Flux réels des fonds (N-PORT)

| Base | Type | Ce qu'elle apporte | Lien |
|---|---|---|---|
| SEC – Form N-PORT Data Sets | OFFICIEL | Positions mensuelles des fonds (hors monétaires), en fichiers trimestriels « allégés » extraits du XML (depuis ≈ fin 2019). Bien plus maniables que les dépôts bruts. | https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets |

---

## Ce qui reste sans source gratuite
- Cours complets et fiables des radiés 2009-2015 : seules des pistes partielles (WIKI, Tiingo) ; sinon CRSP, Norgate, EODHD.
- Comptes structurés et liens clients avant 2009 : Compustat / Compustat Segments.
- Analystes en commun : I/B/E/S (payant) ; aucune alternative gratuite trouvée.
- Short interest des titres cotés avant 2018 : pas d'archive FINRA publique confirmée.
