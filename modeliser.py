"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 4 : la CLASSIFICATION. Question : cet accident est-il grave, oui ou non ?

LE DÉCOUPAGE DES ANNÉES (le même dans tout le projet)
  2019 à 2022 : APPRENTISSAGE. Les modèles voient les accidents AVEC la réponse, comme quand on
                révise avec un corrigé.
  2023        : VALIDATION. Les modèles voient les accidents SANS la réponse. On compte leurs
                erreurs et on s'en sert pour CHOISIR les informations et les réglages, comme un
                examen blanc.
  2024        : TEST FINAL. Une année mise de côté, qui n'a servi à aucun choix : le vrai examen.
                Elle n'est pas utilisée ici mais dans test_final.py.

PLAN DU PROGRAMME
  A. les paramètres (années, informations données aux modèles, réglages)
  B. la préparation des données et la création des 4 modèles
  C. l'apprentissage et la mesure des résultats
  D. le programme principal, qui affiche les résultats

Lancement : python modeliser.py   (après nettoyer_explorer.py)
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from nettoyer_explorer import VARIABLES_APRES_ACCIDENT, titre

# ---- A. PARAMÈTRES ----

FICHIER = "accidents_propres.csv"             # le fichier produit par nettoyer_explorer.py
ANNEES_APPRENTISSAGE = [2019, 2020, 2021, 2022]
ANNEE_VALIDATION = 2023

# Il y a deux sortes d'informations :
# - les CATÉGORIES : le nombre est un code et non une quantité (catégorie de route 1 = autoroute,
#   3 = départementale). L'heure et la vitesse autorisée en font partie, car leur effet ne monte
#   pas régulièrement (80 km/h n'est pas forcément plus grave que 90 km/h) ;
# - les NOMBRES : de vraies quantités (la température, le nombre de voies).

# Informations connues avant tout accident (le lieu, le moment, la route, la météo).
CATEGORIES_AVANT = ["dep", "com", "mois", "jour_semaine", "heure", "lum", "agg", "int", "atm",
                    "catr", "vma", "surf", "plan", "prof", "infra"]
NOMBRES_AVANT = ["nbv", "pluie_mm", "temperature_c"]

# Informations en plus, connues quand quelqu'un donne l'alerte.
CATEGORIES_ALERTE = ["col", "situ"]
NOMBRES_ALERTE = ["nb_vehicules", "moto", "velo", "trottinette", "poids_lourd", "obstacle_fixe"]

# Les 9 informations retenues : 8 choisies parmi 25 parce qu'elles comptent le plus, puis la commune.
#   dep = département, com = commune, catr = catégorie de route, vma = vitesse autorisée,
#   agg = en agglomération ou non, col = type de collision, moto / velo / poids_lourd = présent ou non
ESSENTIEL = ["dep", "com", "catr", "vma", "agg", "col", "moto", "velo", "poids_lourd"]

CATEGORIES = CATEGORIES_AVANT + CATEGORIES_ALERTE
TOUTES = CATEGORIES_AVANT + NOMBRES_AVANT + CATEGORIES_ALERTE + NOMBRES_ALERTE   # les 26
AVANT_ESSENTIEL = ["dep", "com", "catr", "vma", "agg"]   # parmi les 9, celles connues avant l'accident

# Les groupes d'informations que l'on compare pour savoir lesquelles comptent vraiment.
# Les trois derniers vérifient que le modèle ne repose pas sur la seule vitesse (la catégorie de
# route et l'agglomération disent presque la même chose qu'elle).
COMPARAISONS = {
    "Les 9 retenues": ESSENTIEL,
    "Les 26": TOUTES,
    "Sans la commune": [v for v in ESSENTIEL if v != "com"],
    "Avant l'accident (5)": AVANT_ESSENTIEL,
    "9 sans la vitesse": [v for v in ESSENTIEL if v != "vma"],
    "9 sans route ni agglo": [v for v in ESSENTIEL if v not in ("catr", "agg")],
    "9 sans les trois": [v for v in ESSENTIEL if v not in ("vma", "catr", "agg")],
}

# Les réglages retenus. Ils ont été trouvés par regler.py, qui en essaie beaucoup et garde ceux qui
# réussissent le mieux sur 2023.
C_LOGISTIQUE = 0.01       # régression logistique : petit = le modèle reste prudent
PROFONDEUR_ARBRE = 12     # arbre : 12 questions à la suite au maximum
MINIMUM_FEUILLE = 200     # arbre : chaque groupe final contient au moins 200 accidents
FORET_ARBRES = 100        # forêt : nombre d'arbres
FORET_MINIMUM = 20        # forêt : taille minimale des groupes finaux de chaque arbre
SEUILS = [0.2, 0.3, 0.4, 0.5, 0.6]   # seuils essayés pour annoncer « grave »


# ---- B. PRÉPARATION ET MODÈLES ----

def assembler(modele, categories, nombres, foret=False, cible="binary"):
    """Construit la chaîne complète : préparation des informations, puis le modèle.

    Un modèle ne sait lire que des nombres bien présentés, d'où la préparation. Cette fonction sert
    aussi à regression.py (cible="continuous" : la réponse est un score et non oui/non).
    """
    # LA COMMUNE. Il y en a plus de 20 000, trop pour les traiter une par une. On la remplace par la
    # moyenne de la réponse dans cette commune (par exemple : 40 % d'accidents graves).
    # Précaution importante : pendant l'apprentissage, la valeur donnée à un accident est calculée
    # SANS cet accident (découpage en 5 paquets). Sinon le modèle lirait la réponse dans la question.
    # Une commune avec très peu d'accidents reçoit une valeur proche de la moyenne générale.
    commune = [c for c in categories if c == "com"]
    categories = [c for c in categories if c != "com"]
    encodeur = TargetEncoder(target_type=cible, cv=StratifiedKFold(5, shuffle=True, random_state=0))

    if foret:
        # Pour la forêt : une seule colonne par catégorie, avec son numéro (bien plus rapide).
        preparation = ColumnTransformer([
            ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categories),
            ("nombres", "passthrough", nombres),
            ("commune", encodeur, commune),
        ])
    else:
        # Pour les autres : une colonne oui/non par valeur (« route départementale : oui ou non »),
        # et les nombres ramenés à la même échelle.
        preparation = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
            ("nombres", StandardScaler(), nombres),
            ("commune", make_pipeline(encodeur, StandardScaler()), commune),
        ])
    return make_pipeline(preparation, modele)


def creer_modeles(categories, nombres, profondeur=PROFONDEUR_ARBRE, minimum=MINIMUM_FEUILLE,
                  c=C_LOGISTIQUE, foret_arbres=FORET_ARBRES, foret_minimum=FORET_MINIMUM):
    """Les 4 modèles de classification, tous avec les mêmes informations.

    - Référence : répond toujours « pas grave ». Un modèle utile doit faire mieux.
    - Régression logistique : additionne un poids par information et en tire une probabilité.
    - Arbre de décision : pose des questions oui/non à la suite.
    - Forêt aléatoire : fait la moyenne de nombreux arbres différents.
    """
    def preparer(modele, **options):
        return assembler(modele, categories, nombres, **options)

    return {
        "Référence (jamais grave)": preparer(DummyClassifier(strategy="most_frequent")),
        "Régression logistique": preparer(LogisticRegression(C=c, max_iter=2000)),
        "Arbre de décision": preparer(DecisionTreeClassifier(max_depth=profondeur,
                                                             min_samples_leaf=minimum, random_state=0)),
        # random_state=0 : le hasard est fixé, on obtient les mêmes résultats à chaque lancement
        # n_jobs=-1 : la forêt utilise tous les cœurs du processeur
        "Forêt aléatoire": preparer(RandomForestClassifier(n_estimators=foret_arbres, min_samples_leaf=foret_minimum,
                                                           n_jobs=-1, random_state=0), foret=True),
    }


# ---- C. APPRENDRE ET MESURER ----

def mesurer(reel, proba, seuil=0.5):
    """Compare les réponses du modèle à la réalité.

    reel  : la vraie réponse de chaque accident (0 = pas grave, 1 = grave)
    proba : la probabilité « grave » donnée par le modèle (entre 0 et 1)
    seuil : on annonce « grave » quand la probabilité l'atteint
    """
    predit = proba >= seuil
    return {
        "bonnes réponses": accuracy_score(reel, predit),        # part des accidents bien classés
        "graves repérés": recall_score(reel, predit),           # sur les vrais graves, part trouvée
        "alertes justes": precision_score(reel, predit, zero_division=0),  # sur les alertes, part vraie
        "AUC": roc_auc_score(reel, proba),                      # note globale : 0,5 hasard, 1 parfait
    }


def entrainer_sur(apprentissage, validation, variables):
    """Entraîne les 4 modèles avec ces informations et rend leurs probabilités sur la validation."""
    # Garde-fou : ni la réponse, ni une information connue seulement après l'accident
    assert not set(variables) & set(VARIABLES_APRES_ACCIDENT + ["grave", "mortel", "an", "Num_Acc"])
    categories = [v for v in variables if v in CATEGORIES]
    modeles = creer_modeles(categories, [v for v in variables if v not in CATEGORIES])
    probas = {}
    for nom, modele in modeles.items():
        modele.fit(apprentissage[variables], apprentissage["grave"])        # apprendre
        probas[nom] = modele.predict_proba(validation[variables])[:, 1]     # deviner
    return modeles, probas


def comparer(apprentissage, validation):
    """Affiche les résultats de chaque modèle avec chaque groupe d'informations."""
    lignes = []
    for cas, variables in COMPARAISONS.items():
        for nom, proba in entrainer_sur(apprentissage, validation, variables)[1].items():
            if not nom.startswith("Référence"):
                lignes.append({"modèle": nom, "informations": cas, **mesurer(validation["grave"], proba)})
    print(pd.DataFrame(lignes).set_index(["modèle", "informations"]).sort_index(level=0, sort_remaining=False)
          .round(3).to_string())


# ---- D. PROGRAMME PRINCIPAL ----

def charger():
    """Lit le fichier nettoyé. dep et com sont du texte : « 01 » ne doit pas devenir 1."""
    return pd.read_csv(FICHIER, sep=";", dtype={"dep": str, "com": str}, low_memory=False)


def main():
    print("Script écrit par Nolan Desumeur")
    df = charger()
    apprentissage = df[df["an"].isin(ANNEES_APPRENTISSAGE)]
    validation = df[df["an"] == ANNEE_VALIDATION]

    titre("B. DONNÉES")
    for nom, partie in [("Apprentissage 2019-2022", apprentissage), ("Validation 2023", validation)]:
        print(f"   {nom} : {len(partie)} accidents, {partie['grave'].mean() * 100:.1f} % graves")

    titre(f"C. LES {len(ESSENTIEL)} INFORMATIONS RETENUES, résultats sur 2023")
    print("   " + ", ".join(ESSENTIEL))
    modeles, probas = entrainer_sur(apprentissage, validation, ESSENTIEL)
    print(pd.DataFrame({nom: mesurer(validation["grave"], p) for nom, p in probas.items()}).T.round(3).to_string())

    # La matrice de confusion compte les bons et les mauvais classements
    proba = probas["Régression logistique"]
    print("\n   Matrice de confusion de la régression logistique (seuil 0,5) :")
    print(pd.DataFrame(confusion_matrix(validation["grave"], proba >= 0.5),
                       index=["réel pas grave", "réel grave"],
                       columns=["prédit pas grave", "prédit grave"]).to_string())

    # Baisser le seuil : on trouve plus de graves, mais avec plus de fausses alertes
    print("\n   Effet du seuil (régression logistique) :")
    print(pd.DataFrame({s: mesurer(validation["grave"], proba, s) for s in SEUILS}).T
          .drop(columns="AUC").rename_axis("seuil").round(3).to_string())

    # Le début de l'arbre : on peut lire les premières questions qu'il pose
    pipeline = modeles["Arbre de décision"]
    noms = [n.split("__")[1] for n in pipeline[0].get_feature_names_out()]
    print("\n   Les 3 premiers niveaux de l'arbre (colonne 0/1 : <= 0.50 veut dire « non » ; com : part de graves de la commune, 0 = moyenne) :")
    print(export_text(pipeline[-1], feature_names=noms, max_depth=2))

    titre("D. AUTRES JEUX D'INFORMATIONS, résultats sur 2023")
    comparer(apprentissage, validation)


if __name__ == "__main__":
    main()
