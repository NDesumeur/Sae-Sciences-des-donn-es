"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Étape 4 : modèles de classification (grave / pas grave).

Apprend sur 2019-2022 et compare les modèles sur 2023.
2024 est gardée de côté pour le test final : ce programme ne l'utilise pas.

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

FICHIER = "accidents_propres.csv"
ANNEES_APPRENTISSAGE = [2019, 2020, 2021, 2022]
ANNEE_VALIDATION = 2023

# Catégories : le numéro est un code, pas une quantité (une colonne 0/1 par valeur).
# L'heure et la vitesse autorisée en font partie car leur effet ne monte pas régulièrement.
CATEGORIES_AVANT = ["dep", "com", "mois", "jour_semaine", "heure", "lum", "agg", "int", "atm",
                    "catr", "vma", "surf", "plan", "prof", "infra"]
NOMBRES_AVANT = ["nbv", "pluie_mm", "temperature_c"]

# Informations en plus, connues quand on donne l'alerte.
CATEGORIES_ALERTE = ["col", "situ"]
NOMBRES_ALERTE = ["nb_vehicules", "moto", "velo", "trottinette", "poids_lourd", "obstacle_fixe"]

# Les 9 informations retenues : 8 choisies parmi 25 parce qu'elles comptent le plus, puis la commune.
ESSENTIEL = ["dep", "com", "catr", "vma", "agg", "col", "moto", "velo", "poids_lourd"]
CATEGORIES = CATEGORIES_AVANT + CATEGORIES_ALERTE
AVANT_ESSENTIEL = ["dep", "com", "catr", "vma", "agg"]  # celles qu'on connaît avant l'accident
TOUTES = CATEGORIES_AVANT + NOMBRES_AVANT + CATEGORIES_ALERTE + NOMBRES_ALERTE

# Jeux d'informations comparés. Les trois derniers vérifient que le modèle ne repose pas sur la
# seule vitesse (la route et l'agglomération disent presque la même chose qu'elle).
COMPARAISONS = {
    "Les 9 retenues": ESSENTIEL,
    "Les 26": TOUTES,
    "Sans la commune": [v for v in ESSENTIEL if v != "com"],
    "Avant l'accident (5)": AVANT_ESSENTIEL,
    "9 sans la vitesse": [v for v in ESSENTIEL if v != "vma"],
    "9 sans route ni agglo": [v for v in ESSENTIEL if v not in ("catr", "agg")],
    "9 sans les trois": [v for v in ESSENTIEL if v not in ("vma", "catr", "agg")],
}

# Meilleurs réglages trouvés par regler.py (AUC sur 2023).
C_LOGISTIQUE = 0.01
PROFONDEUR_ARBRE = 12
MINIMUM_FEUILLE = 200
FORET_ARBRES = 100
FORET_MINIMUM = 20
SEUILS = [0.2, 0.3, 0.4, 0.5, 0.6]


# ---- B. PRÉPARATION ET MODÈLES ----

def creer_modeles(categories, nombres, profondeur=PROFONDEUR_ARBRE, minimum=MINIMUM_FEUILLE,
                  c=C_LOGISTIQUE, foret_arbres=FORET_ARBRES, foret_minimum=FORET_MINIMUM):
    """Tous les modèles reçoivent les mêmes informations."""
    # Il y a trop de communes pour une colonne chacune : on remplace la commune par sa part d'accidents
    # graves à l'apprentissage. Pendant l'apprentissage, la part donnée à un accident est calculée sans lui
    # (découpage en 5 paquets), sinon le modèle verrait la réponse. Commune rare : proche de la moyenne.
    commune = [c for c in categories if c == "com"]
    categories = [c for c in categories if c != "com"]

    def part_de_graves():
        return TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0))

    def preparer(modele):
        preparation = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
            ("nombres", StandardScaler(), nombres),
            ("commune", make_pipeline(part_de_graves(), StandardScaler()), commune),
        ])
        return make_pipeline(preparation, modele)

    # Forêt : une seule colonne par catégorie (son numéro), bien plus rapide pour elle.
    def numeroter(modele):
        preparation = ColumnTransformer([
            ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categories),
            ("nombres", "passthrough", nombres),
            ("commune", part_de_graves(), commune),
        ])
        return make_pipeline(preparation, modele)

    return {
        "Référence (jamais grave)": preparer(DummyClassifier(strategy="most_frequent")),
        "Régression logistique": preparer(LogisticRegression(C=c, max_iter=2000)),
        "Arbre de décision": preparer(DecisionTreeClassifier(max_depth=profondeur,
                                                             min_samples_leaf=minimum, random_state=0)),
        "Forêt aléatoire": numeroter(RandomForestClassifier(n_estimators=foret_arbres, min_samples_leaf=foret_minimum,
                                                            n_jobs=-1, random_state=0)),
    }


def mesurer(reel, proba, seuil=0.5):
    predit = proba >= seuil
    return {
        "bonnes réponses": accuracy_score(reel, predit),
        "graves repérés": recall_score(reel, predit),
        "alertes justes": precision_score(reel, predit, zero_division=0),
        "AUC": roc_auc_score(reel, proba),
    }


# ---- C. COMPARER LES JEUX D'INFORMATIONS ----

def entrainer_sur(apprentissage, validation, variables):
    """Entraîne les modèles avec ces informations et rend leurs probabilités sur la validation."""
    # Garde-fou : aucune réponse ni information connue après l'accident
    assert not set(variables) & set(VARIABLES_APRES_ACCIDENT + ["grave", "mortel", "an", "Num_Acc"])
    categories = [v for v in variables if v in CATEGORIES]
    modeles = creer_modeles(categories, [v for v in variables if v not in CATEGORIES])
    probas = {}
    for nom, modele in modeles.items():
        modele.fit(apprentissage[variables], apprentissage["grave"])
        probas[nom] = modele.predict_proba(validation[variables])[:, 1]
    return modeles, probas


def comparer(apprentissage, validation):
    lignes = []
    for cas, variables in COMPARAISONS.items():
        for nom, proba in entrainer_sur(apprentissage, validation, variables)[1].items():
            if not nom.startswith("Référence"):
                lignes.append({"modèle": nom, "informations": cas, **mesurer(validation["grave"], proba)})
    print(pd.DataFrame(lignes).set_index(["modèle", "informations"]).sort_index(level=0, sort_remaining=False)
          .round(3).to_string())


# ---- PROGRAMME PRINCIPAL ----

def charger():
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

    proba = probas["Régression logistique"]
    print("\n   Matrice de confusion de la régression logistique (seuil 0,5) :")
    print(pd.DataFrame(confusion_matrix(validation["grave"], proba >= 0.5),
                       index=["réel pas grave", "réel grave"],
                       columns=["prédit pas grave", "prédit grave"]).to_string())

    print("\n   Effet du seuil (régression logistique) :")
    print(pd.DataFrame({s: mesurer(validation["grave"], proba, s) for s in SEUILS}).T
          .drop(columns="AUC").rename_axis("seuil").round(3).to_string())

    pipeline = modeles["Arbre de décision"]
    noms = [n.split("__")[1] for n in pipeline[0].get_feature_names_out()]
    print("\n   Les 3 premiers niveaux de l'arbre (colonne 0/1 : <= 0.50 veut dire « non » ; com : part de graves de la commune, 0 = moyenne) :")
    print(export_text(pipeline[-1], feature_names=noms, max_depth=2))

    titre("D. AUTRES JEUX D'INFORMATIONS, résultats sur 2023")
    comparer(apprentissage, validation)


if __name__ == "__main__":
    main()
