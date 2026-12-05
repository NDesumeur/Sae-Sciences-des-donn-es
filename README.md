# SAÉ Sciences des données : gravité des accidents de la route

Peut-on prévoir si un accident sera **grave** (au moins un tué ou un hospitalisé) ?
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

Les programmes, dans l'ordre du projet. Ils se lancent depuis le dossier du dépôt.

| Programme | Ce qu'il fait | Durée |
|---|---|---|
| `recuperer_et_relier.py` | Télécharge accidents et météo, les relie, écrit `accidents_meteo_2019_2024.csv` | Très long la première fois, plusieurs Go dans `donnees/`. **Inutile ici** : le résultat est fourni |
| `nettoyer_explorer.py` | Nettoie et écrit `accidents_propres.csv` | moins d'une minute |
| `analyser_visualiser.py` | Dessine les graphiques dans `graphiques/` | moins d'une minute |
| `modeliser.py` | Compare les modèles sur 2023 | environ une minute |
| `regler.py` | Cherche les meilleurs réglages de chaque modèle | une dizaine de minutes ou plus |
| `application.py` | Essayer les modèles et leurs réglages dans une fenêtre | |

`aide.py` (textes de l'onglet « Comprendre ») et `graphiques_appli.py` (dessins de l'application)
ne se lancent pas seuls.

## Données

| Fichier | Contenu |
|---|---|
| `accidents_meteo_2019_2024.csv` | 309 756 accidents avec la météo, avant nettoyage |
| `accidents_propres.csv` | 298 590 accidents nettoyés, 41 colonnes |

Séparateur `;`. Sources publiques sur data.gouv.fr : accidents corporels de la circulation (BAAC) et
données climatologiques horaires de Météo-France.

## Méthode

- Réponse à prévoir : `grave` (36 % des accidents). C'est une classification à deux classes.
- Apprentissage sur 2019 à 2022, comparaison sur 2023. **2024 est réservée au test final** : aucun
  modèle ne l'a utilisée.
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

## Reste à faire

- Régression sur un score de 0 à 2 (léger, hospitalisé, tué).
- Test final sur 2024, une seule fois, quand plus rien ne change.
