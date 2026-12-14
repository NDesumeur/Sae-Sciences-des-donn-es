# SAÉ Sciences des données : gravité des accidents de la route

Peut-on prévoir si un accident sera **grave** (au moins un tué ou un hospitalisé), et à quel point ?
Accidents de métropole de 2019 à 2024 (fichiers BAAC) reliés à la météo horaire de Météo-France.

## Installation

Python 3.11 ou plus récent, puis :

```powershell
pip install -r requirements.txt
```

## Lancer

Les deux fichiers de données sont déjà dans le dépôt : l'application marche tout de suite.

```powershell
python application.py
```

L'application s'ouvre sur l'onglet **Commencer ici**, qui explique quoi faire. Laisser la souris sur un
bouton, une case ou un titre de colonne affiche une explication.

Les programmes, dans l'ordre du projet. Ils se lancent depuis le dossier du dépôt.

| Programme | Ce qu'il fait | Durée |
|---|---|---|
| `recuperer_et_relier.py` | Télécharge accidents et météo, les relie, écrit `accidents_meteo_2019_2024.csv` | Très long la première fois, plusieurs Go dans `donnees/`. **Inutile ici** : le résultat est fourni |
| `nettoyer_explorer.py` | Nettoie et écrit `accidents_propres.csv` | moins d'une minute |
| `analyser_visualiser.py` | Dessine les graphiques dans `graphiques/` | moins d'une minute |
| `modeliser.py` | Classification (grave ou pas) sur 2023 | environ une minute |
| `regler.py` | Cherche les meilleurs réglages de la classification | une dizaine de minutes ou plus |
| `regression.py` | Régression (score de 0 à 2) sur 2023 ; `python regression.py regler` cherche ses réglages | environ une minute, plus long pour les réglages |
| `test_final.py` | Test final sur 2024 | quelques secondes |
| `bilan.py` | Note toutes les méthodes dans un tableau compare les deux études (ajouter « mortel » ne dégrade pas la prévision de « grave ») et montre où la forêt se trompe | environ une minute |
| `application.py` | Essayer les modèles et leurs réglages dans une fenêtre | |

`calculs.py` (calculs de l'application), `aide.py` (tous ses textes) et `graphiques_appli.py` (ses
dessins) ne se lancent pas seuls.

## Données

| Fichier | Contenu |
|---|---|
| `accidents_meteo_2019_2024.csv` | 309 756 accidents avec la météo, avant nettoyage |
| `accidents_propres.csv` | 298 590 accidents nettoyés, 41 colonnes |

Séparateur `;`. Sources publiques sur data.gouv.fr : accidents corporels de la circulation (BAAC) et
données climatologiques horaires de Météo-France.

## Méthode

- Classification : `grave` (36 % des accidents).
- Régression : score 0 (ni tué ni hospitalisé), 1 (hospitalisé), 2 (tué), soit `grave + mortel`.
- Apprentissage sur 2019 à 2022, choix sur 2023. **2024 n'a servi à aucun choix** : elle est utilisée
  une fois, pour le test final.
- Les informations connues seulement après l'accident (âge, équipement, nombre de personnes, piéton)
  ne sont jamais données aux modèles.
- 9 informations retenues : département, commune, catégorie de route, vitesse autorisée,
  agglomération, type de collision, moto, vélo, poids lourd.
- La commune est remplacée par sa part d'accidents graves à l'apprentissage (calculée sans l'accident
  en cours).

## Résultats sur 2023 (seuil 50 %)

| Modèle | Bonnes réponses | Graves repérés | Alertes justes | AUC |
|---|---|---|---|---|
| Référence (jamais grave) | 64,1 % | 0 % | aucune alerte | 0,500 |
| Régression logistique | 76,7 % | 61,6 % | 70,0 % | 0,822 |
| Arbre de décision | 77,2 % | 69,4 % | 67,8 % | 0,826 |
| Forêt aléatoire | 77,5 % | 69,4 % | 68,4 % | 0,834 |

AUC : 0,5 = hasard, 1 = parfait.

## Régression sur 2023

| Modèle | MAE | RMSE | R² | Mortels dans les 10 % les mieux notés |
|---|---|---|---|---|
| Référence (score moyen) | 0,536 | 0,599 | 0,000 | 10 % |
| Régression linéaire | 0,386 | 0,511 | 0,272 | 29 % |
| Arbre de régression | 0,360 | 0,503 | 0,294 | 35 % |
| Forêt de régression | 0,358 | 0,498 | 0,307 | 35 % |

RMSE et MAE : erreurs, plus bas = mieux. Répondre toujours 0 donnerait une MAE de 0,417 (0 est le cas
le plus fréquent) : on juge surtout la RMSE et le R².

## Test final sur 2024

| Modèle | AUC (grave ou pas) | Modèle | R² (score) |
|---|---|---|---|
| Référence | 0,500 | Référence | 0,000 |
| Régression logistique | 0,811 | Régression linéaire | 0,252 |
| Arbre de décision | 0,815 | Arbre de régression | 0,267 |
| Forêt aléatoire | 0,822 | Forêt de régression | 0,283 |

En 2024, la forêt repère 69 % des accidents graves avec 67 % d'alertes justes.

## Bilan : toutes les méthodes notées (2024)

« Résultats » est mesuré (AUC ou RMSE), « Simplicité » est notre jugement, « Rapidité » vient du temps
d'apprentissage. Note sur 20 = 2 x Résultats + Simplicité + Rapidité.

| Méthode | Résultats /5 | Simplicité /5 | Rapidité /5 | Note /20 |
|---|---|---|---|---|
| Régression logistique | 4,8 | 4 | 5 | 18,7 |
| Arbre de décision | 4,9 | 3 | 4 | 16,8 |
| Forêt aléatoire | 5,0 | 2 | 4 | 16,0 |
| Régression linéaire | 4,4 | 4 | 5 | 17,8 |
| Arbre de régression | 4,7 | 3 | 4 | 16,4 |
| Forêt de régression | 5,0 | 2 | 4 | 16,0 |

La rapidité dépend de l'ordinateur. Les forêts ont les meilleurs résultats, de très peu ; les
régressions simples sont le meilleur compromis.

En 2024, la forêt repère 86 % des accidents graves sur départementale, mais 45 % sur route communale et
50 % sur autoroute, où ils sont plus rares.

## Ce qui a été essayé pour faire mieux

Mesuré en AUC sur 2023, et vérifié sur 2022 (apprentissage 2019 à 2021) pour les deux premières lignes.

| Essai | Gain | Décision |
|---|---|---|
| Donner les 26 informations, ou ajouter heure, obstacle fixe et emplacement | forêt +0,003, logistique +0,003 à +0,004 | Non gardé : plus compliqué pour presque rien |
| Moins « lisser » la part de graves de la commune | logistique +0,003, forêt aucun | Non gardé : un réglage de plus à expliquer |
| Autres réglages de la forêt (informations tirées à chaque question) | aucun | Réglage par défaut gardé |
| Boosting | très faible sur la forêt | Écarté : plus difficile à expliquer |

Avec ces informations, les modèles plafonnent autour de 0,84. Pour aller plus loin il faudrait des
données absentes du fichier (vitesse réelle, violence du choc).

## Limites

- 2023 a servi à choisir les informations et les réglages : ces scores sont un peu optimistes.
- La part de graves d'une commune peut refléter la façon d'enregistrer les accidents.
- La vitesse réelle et la violence du choc ne sont pas dans les données.
- Un lien observé n'est pas forcément une cause.
