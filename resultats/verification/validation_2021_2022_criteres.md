# Validation 2021-2022 — critères écrits AVANT la lecture (2026-12-11)

Mesures sur les 24 mois de validation (rendement de 2021-01 à 2022-12), nettes de frais, excédent sur le S&P 500.

1. **Un scoreur « bat le S&P 500 en validation »** si : excédent annualisé > 0, IR > 0, ET l'excédent reste > 0 sans
   ses 3 meilleurs mois. Sinon : « ne bat pas » (ou « fragile » si seul le retrait des 3 meilleurs mois le fait
   passer sous 0).
2. **La règle fixe est préférée au scoreur seul** si son IR est supérieur ; on rapporte aussi l'écart de gain et de
   perte maximale (choix rendement / régularité laissé à l'utilisateur).
3. **B chef_lineaire (GNN) — candidat d'exception** : retenu comme gérant seulement s'il bat la règle fixe sur le
   même scoreur EN IR ET EN GAIN (graine médiane), ET si l'ensemble des 10 graines va dans le même sens. Sinon la
   règle fixe reste le gérant.
4. **Hypothèse de l'utilisateur à trancher** : « le GNN généralise mieux dans le temps ». Confirmée si le GNN
   (seul ou avec la règle) a le meilleur IR des 3 scoreurs en validation, OU la plus faible baisse d'IR du scoreur
   seul entre 2013-2020 (tableau final à 30 graines : 1,21 / 1,13 / 0,91 pour lin50 sans voisins / sans voisins /
   GNN) et 2021-2022.
5. Aucune modification de modèle après cette lecture ne pourra être jugée sur 2021-2022 (lue une seule fois).
