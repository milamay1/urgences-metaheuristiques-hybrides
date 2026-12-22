# urgences-metaheuristiques-hybrides
Affectation des patients aux urgences (MIMIC-IV-ED Demo) : algorithme génétique, recuit simulé, leur hybridation, et hybridations avec Random Forest. Interface Gradio.
# Affectation des patients aux urgences : métaheuristiques et hybridations

Mini-projet du module Métaheuristiques et algorithmes évolutionnaires (Master 2 IA, Université de Béjaïa).

## Objectif

Décider dans quel ordre et sur quel poste soigner chaque patient, pour réduire l’attente (surtout des cas graves) et équilibrer la charge des postes.

## Méthodes

- FCFS (premier arrivé, premier servi), comme référence
- Algorithme génétique (AG)
- Recuit simulé (SA)
- Hybride AG + SA (60 % du budget pour l’AG, 40 % pour le SA)
- Random Forest pour prédire la durée des soins, combiné avec l’AG et AG + SA
- Interface Gradio

## Résultats (60 patients, 10 postes)

Gain sur l’objectif par rapport à FCFS :

| Méthode | Gain |
|---|---|
| AG | environ 23 % |
| SA | environ 15 % |
| AG + SA | environ 29 % (meilleure configuration) |

- L’écart entre AG et AG + SA est du même ordre que l’écart-type : il n’est pas forcément significatif.
- Le Random Forest n’apporte pas de gain ici (R² proche de 0).
- Avec 90 patients, les gains tombent à environ 7 à 12 % car le système sature.

## Contenu

- `ProjetMH_AG_SA_RF.ipynb` : notebook principal
-  Fichiers `.csv` et `.py` : données et scripts de préparation
## Exécution

```bash
pip install numpy pandas matplotlib scikit-learn scipy gradio jupyter
jupyter notebook ProjetMH_AG_SA_RF.ipynb
```

## Données

MIMIC-IV-ED Demo (PhysioNet), licence ODbL. Les durées des soins sont dérivées de la durée de séjour (hypothèse de travail).

## Auteure

Thamila May
Leila Mezemate
