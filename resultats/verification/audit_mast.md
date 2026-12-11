# Audit MAST du système multi-agent (30/11/2026 23:43)

## Indicateurs automatiques

- lancements d'agents : 8
- remises vérifiées : 1
- contrats non conformes au 1er essai (1.1) : 0
- contrats encore non conformes au 2e essai (1.1) : 0
- remises non vérifiées, type d'agent inconnu (3.2) : 0
- réponses QUESTION (2.2, bon signe) : 0
- rapports sans preuve chiffrée ni fichier:ligne (2.6) : 0
- rapports en confiance basse (à revoir) : 0
- taux de conformité au 1er essai : 100 %

## Lancements par agent

- testeur : 5
- general-purpose : 2
- claude-code-guide : 1

## Les 14 modes MAST et nos contrôles

| Mode | Famille | Contrôle en place |
|---|---|---|
| 1.1 désobéir à la spécification de la tâche | spécification | consigne via tache_courante.json ; contrat de sortie |
| 1.2 désobéir au rôle | spécification | outils par agent (registre) ; agents « lecture » sans Write/Edit (test) |
| 1.3 répétition d'étapes | spécification | cycle.py : ABANDON si même signature d'échec ; budget de tours |
| 1.4 perte de l'historique | spécification | tableau partagé + tache_courante.json (mémoire niveaux 2-3) |
| 1.5 ignorer les conditions d'arrêt | spécification | machine à états (états finaux TERMINE / ABANDON) |
| 2.1 réinitialisation de la conversation | désalignement | état persistant sur disque, pas dans un agent |
| 2.2 ne pas demander de clarification | désalignement | sortie « QUESTION : » acceptée par tous les contrats |
| 2.3 dérive de la tâche | désalignement | consigne courte + plafond de lignes ; À JUGER sur les rapports |
| 2.4 rétention d'information | désalignement | dépôt automatique de chaque rapport sur le tableau |
| 2.5 ignorer l'apport d'un autre agent | désalignement | règle commune « lis le tableau » ; À JUGER |
| 2.6 décalage raisonnement / action | désalignement | affirmations avec preuve + confiance ; À JUGER |
| 3.1 arrêt prématuré | vérification | verdict par pytest (cycle.py) ; barrière à 14 contrôles |
| 3.2 vérification absente ou incomplète | vérification | relecteur-code ‖ testeur ; tests ; banc d'essai |
| 3.3 vérification erronée | vérification | test ROUGE exigé avant correction (refus s'il passe déjà) |

À JUGER par le superviseur (lecture des tableaux archivés) : 2.3, 2.5, 2.6 ; tout indicateur non nul ci-dessus mène à une correction (consigne d'agent, contrat ou test).
