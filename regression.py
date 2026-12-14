"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 5 : la RÉGRESSION. Question : à quel point cet accident est-il grave ?

LE SCORE À PRÉVOIR
  0 = ni tué ni hospitalisé
  1 = au moins un hospitalisé
  2 = au moins un tué
La classification (modeliser.py) met hospitalisés et tués dans le même sac. Ici on garde la
différence : annoncer 0 pour un accident mortel est une plus grosse erreur qu'annoncer 1.

LES ANNÉES
  2019 à 2022 : les modèles apprennent (avec la réponse)
  2023        : on compare les modèles et on choisit les réglages (examen blanc)
  2024        : test final, dans test_final.py seulement

Lancement : python regression.py            (résultats avec les réglages retenus)
            python regression.py regler     (cherche les meilleurs réglages, plusieurs minutes)
"""

import sys
from itertools import product

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.tree import DecisionTreeRegressor

import modeliser
from nettoyer_explorer import VARIABLES_APRES_ACCIDENT, titre

# ---- A. PARAMÈTRES ----

REFERENCE = "Référence (score moyen)"
LINEAIRE, ARBRE, FORET = "Régression linéaire", "Arbre de régression", "Forêt de régression"

# Réglages retenus, trouvés par « python regression.py regler » (erreur RMSE la plus petite sur 2023).
ALPHA_LINEAIRE = 300.0    # régression linéaire : grand = le modèle reste prudent
PROFONDEUR_ARBRE = 12     # arbre : 12 questions à la suite au maximum
MINIMUM_FEUILLE = 50      # arbre : au moins 50 accidents par groupe final
FORET_ARBRES = 100        # forêt : nombre d'arbres
FORET_MINIMUM = 20        # forêt : taille minimale des groupes de chaque arbre

# Les valeurs essayées pendant la recherche des réglages : toutes les combinaisons sont testées.
GRILLES = {
    LINEAIRE: {"alpha": [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]},
    ARBRE: {"profondeur": [4, 6, 8, 10, 12, 15, 20, 30], "minimum": [25, 50, 100, 200, 500, 1000]},
    FORET: {"foret_arbres": [100, 300], "foret_minimum": [5, 10, 20, 50, 100]},
}


# ---- B. MODÈLES ET MESURES ----

def score(df):
    """La réponse à prévoir : grave + mortel donne 0, 1 ou 2 (un accident mortel est aussi grave)."""
    return df["grave"] + df["mortel"]


def creer_modeles(categories, nombres, alpha=ALPHA_LINEAIRE, profondeur=PROFONDEUR_ARBRE,
                  minimum=MINIMUM_FEUILLE, foret_arbres=FORET_ARBRES, foret_minimum=FORET_MINIMUM):
    """Les 4 modèles de régression.

    - Référence : donne à tous les accidents le score moyen. Un modèle utile doit faire mieux.
    - Régression linéaire (version « Ridge ») : additionne un poids par information.
    - Arbre : questions oui/non ; le score d'un groupe est la moyenne de ses accidents.
    - Forêt : moyenne de nombreux arbres différents.
    """
    def preparer(modele, **options):
        # même préparation que pour la classification (voir modeliser.assembler)
        return modeliser.assembler(modele, categories, nombres, cible="continuous", **options)

    return {
        REFERENCE: preparer(DummyRegressor(strategy="mean")),
        LINEAIRE: preparer(Ridge(alpha=alpha)),
        ARBRE: preparer(DecisionTreeRegressor(max_depth=profondeur, min_samples_leaf=minimum, random_state=0)),
        # max_features="sqrt" : chaque question choisit parmi quelques informations tirées au sort,
        # ce qui rend les arbres différents les uns des autres
        FORET: preparer(RandomForestRegressor(n_estimators=foret_arbres, min_samples_leaf=foret_minimum,
                                              max_features="sqrt", n_jobs=-1, random_state=0), foret=True),
    }


def mesurer(validation, prevu):
    """Compare les scores annoncés à la réalité.

    validation : les accidents, avec leurs colonnes grave et mortel
    prevu      : le score annoncé par le modèle pour chacun
    """
    reel = score(validation)
    r2 = r2_score(reel, prevu)

    # On prend les 10 % d'accidents les mieux notés : combien des accidents mortels y trouve-t-on ?
    tete = np.argsort(-prevu, kind="stable")[: len(prevu) // 10]
    mortels = validation["mortel"].to_numpy()
    # Si le modèle donne le même score à tous, il ne classe rien : un dixième des mortels, au hasard
    retrouves = mortels[tete].sum() / mortels.sum() if np.ptp(prevu) > 1e-9 else 0.1

    return {
        "erreur moyenne (MAE)": mean_absolute_error(reel, prevu),        # écart moyen au vrai score
        "RMSE": float(np.sqrt(mean_squared_error(reel, prevu))),         # idem, grosses erreurs comptées plus
        "R²": r2 if abs(r2) >= 0.0005 else 0.0,                          # part des différences expliquée
        "mortels dans les 10 % les mieux notés": retrouves,
        "AUC grave": roc_auc_score(validation["grave"], prevu),          # pour comparer à la classification
    }


def entrainer_sur(apprentissage, validation, variables):
    """Entraîne les 4 modèles avec ces informations et rend leurs scores sur la validation."""
    # Garde-fou : ni la réponse, ni une information connue seulement après l'accident
    assert not set(variables) & set(VARIABLES_APRES_ACCIDENT + ["grave", "mortel", "an", "Num_Acc"])
    categories = [v for v in variables if v in modeliser.CATEGORIES]
    modeles = creer_modeles(categories, [v for v in variables if v not in modeliser.CATEGORIES])
    prevus = {}
    for nom, modele in modeles.items():
        modele.fit(apprentissage[variables], score(apprentissage))     # apprendre
        prevus[nom] = modele.predict(validation[variables])            # deviner
    return modeles, prevus


def chercher(apprentissage, validation, nom):
    """Essaie tous les réglages d'un modèle et les classe, la plus petite erreur d'abord."""
    variables = modeliser.ESSENTIEL
    categories = [v for v in variables if v in modeliser.CATEGORIES]
    nombres = [v for v in variables if v not in modeliser.CATEGORIES]
    essais = []
    for valeurs in product(*GRILLES[nom].values()):
        reglage = dict(zip(GRILLES[nom], valeurs))
        modele = creer_modeles(categories, nombres, **reglage)[nom]
        modele.fit(apprentissage[variables], score(apprentissage))
        prevu = modele.predict(validation[variables])
        essais.append({**reglage, "RMSE 2023": mesurer(validation, prevu)["RMSE"]})
    return pd.DataFrame(essais).sort_values("RMSE 2023")


# ---- C. PROGRAMME PRINCIPAL ----

def main():
    print("Script écrit par Nolan Desumeur")
    df = modeliser.charger()
    apprentissage = df[df["an"].isin(modeliser.ANNEES_APPRENTISSAGE)]
    validation = df[df["an"] == modeliser.ANNEE_VALIDATION]

    if "regler" in sys.argv:
        for nom in GRILLES:
            resultats = chercher(apprentissage, validation, nom)
            titre(f"{nom} : {len(resultats)} réglages, les 8 meilleurs")
            print(resultats.head(8).round(5).to_string(index=False))
        return

    titre("B. LE SCORE À PRÉVOIR")
    for nom, partie in [("Apprentissage 2019-2022", apprentissage), ("Validation 2023", validation)]:
        parts = score(partie).value_counts(normalize=True).sort_index() * 100
        print(f"   {nom} : " + " | ".join(f"score {s} : {p:.1f} %" for s, p in parts.items()))

    titre(f"C. LES {len(modeliser.ESSENTIEL)} INFORMATIONS RETENUES, résultats sur 2023")
    prevus = entrainer_sur(apprentissage, validation, modeliser.ESSENTIEL)[1]
    print(pd.DataFrame({nom: mesurer(validation, p) for nom, p in prevus.items()}).T.round(4).to_string())
    print(f"\n   Repère : annoncer toujours 0 donnerait une MAE de {score(validation).mean():.3f}.")

    print("\n   Score moyen annoncé selon la gravité réelle :")
    print(pd.DataFrame({nom: pd.Series(p, index=validation.index).groupby(score(validation)).mean()
                        for nom, p in prevus.items()}).rename_axis("score réel").round(3).to_string())

    titre("D. AUTRES JEUX D'INFORMATIONS, résultats sur 2023")
    lignes = []
    for cas in ["Les 26", "Sans la commune", "Avant l'accident (5)"]:
        for nom, p in entrainer_sur(apprentissage, validation, modeliser.COMPARAISONS[cas])[1].items():
            if nom != REFERENCE:
                lignes.append({"modèle": nom, "informations": cas, **mesurer(validation, p)})
    print(pd.DataFrame(lignes).set_index(["modèle", "informations"]).round(4).to_string())


if __name__ == "__main__":
    main()
