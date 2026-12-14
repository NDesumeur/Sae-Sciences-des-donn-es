"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Tous les textes d'explication de l'application. Modifiables sans toucher au reste.
"""

import modeliser as m
import regression as r

# ---- ONGLET « COMMENCER ICI » : (titre, [(mot en gras ou "", explication)]) ----
GUIDE = [
    ("À quoi sert cette application ?", [
        ("", "On a réuni les accidents de la route de France métropolitaine de 2019 à 2024. L'application entraîne "
             "des modèles (de petites « intelligences artificielles ») à deviner si un accident est grave, puis "
             "mesure s'ils devinent bien. Aucune connaissance en informatique n'est nécessaire."),
    ]),
    ("Les 3 périodes : 2019-2022, 2023 et 2024", [
        ("2019 à 2022 : apprendre", "le modèle voit environ 196 000 accidents AVEC leur gravité réelle, comme quand on "
                                    "révise avec un corrigé."),
        ("2023 : l'examen blanc", "environ 51 600 accidents qu'il n'a pas vus. On compare ses réponses à la réalité et "
                                  "on CHOISIT les informations et les réglages qui marchent le mieux."),
        ("2024 : le vrai examen", "environ 51 000 accidents mis de côté depuis le début. Rien n'a été choisi avec : "
                                  "c'est le résultat le plus honnête. On ne change plus rien après."),
    ]),
    ("Deux façons de poser la question", [
        ("Grave ou pas (classification)", "le modèle répond par une probabilité d'accident grave. Grave = au moins "
                                          "un tué ou un hospitalisé."),
        ("Score de 0 à 2 (régression)", "le modèle répond par une note : 0 = ni tué ni hospitalisé, 1 = "
                                        "hospitalisé, 2 = tué. Cela garde la différence entre blessé et tué."),
    ]),
    ("Votre première démonstration (1 minute)", [
        ("Étape 1", "ouvrez l'onglet « Grave ou pas » et cliquez sur « Lancer les modèles », sans rien changer."),
        ("Étape 2", "en haut, comparez la colonne « Réalité » avec ce que les modèles annoncent."),
        ("Étape 3", "en bas, lisez les grands chiffres, puis le tableau (la ligne verte est le meilleur modèle)."),
        ("Étape 4", "cliquez sur « Voir les graphiques »."),
        ("Étape 5", "faites pareil dans l'onglet « Score de 0 à 2 »."),
        ("Étape 6", "ouvrez « Test final 2024 » pour voir ce que valent les modèles sur une année neuve."),
        ("Étape 7", "ouvrez « Bilan » : toutes les méthodes notées dans un seul tableau."),
    ]),
    ("Pour essayer par vous-même", [
        ("", "Changez une seule chose à la fois (une information décochée, un réglage), relancez, et comparez la "
             "nouvelle ligne avec la précédente : les tableaux gardent tous les lancements."),
        ("", "Laissez la souris immobile sur un bouton, une case ou un titre de colonne : une explication apparaît."),
        ("", "Pour revenir au point de départ : « Meilleurs réglages » et « Les 9 »."),
    ]),
]

# ---- ONGLET « COMPRENDRE » ----
PARTIES = [
    ("La question posée", [
        ("", "Un accident sera-t-il grave ? Et à quel point ? On y répond de deux façons : la classification (grave "
             "ou pas) et la régression (score de 0 à 2)."),
        ("", "Les modèles apprennent sur les accidents de 2019 à 2022. On les compare sur ceux de 2023, qu'ils n'ont "
             "jamais vus. 2024 sert au test final, une fois que tout est choisi."),
    ]),
    ("Les modèles « grave ou pas »", [
        ("Référence (jamais grave)", "Répond toujours « pas grave », la réponse la plus fréquente. Elle ne regarde "
                                     "aucune information : c'est le score minimum à battre."),
        ("Régression logistique", "Donne un poids à chaque valeur d'une information (par exemple « route "
                                  "départementale »). Elle additionne les poids de l'accident et transforme le total "
                                  "en probabilité. Poids positif : vers « grave ». Malgré son nom, elle sert à "
                                  "classer."),
        ("Arbre de décision", "Pose des questions oui/non à la suite, par exemple « la commune a-t-elle plus "
                              "d'accidents graves que la moyenne ? ». À la fin, l'accident arrive dans un groupe ; la "
                              "probabilité est la part d'accidents graves de ce groupe."),
        ("Forêt aléatoire", "Construit beaucoup d'arbres, chacun sur un tirage différent des accidents et des "
                            "informations, puis fait la moyenne. Plus stable qu'un arbre seul."),
    ]),
    ("Les modèles « score de 0 à 2 »", [
        ("Référence (score moyen)", "Donne à tous les accidents le score moyen de l'apprentissage (environ 0,42). "
                                    "C'est le minimum à battre."),
        ("Régression linéaire", "Additionne un poids par valeur d'information : le total est directement le score. "
                                "(Version « Ridge » : les poids sont retenus pour éviter les excès.)"),
        ("Arbre de régression", "Mêmes questions oui/non ; le score d'un groupe est la moyenne des scores de ses "
                                "accidents."),
        ("Forêt de régression", "Moyenne de nombreux arbres de régression."),
    ]),
    ("Les réglages", [
        ("Seuil (annoncer « grave » à partir de)", "Seulement pour « grave ou pas ». Plus bas : on repère plus "
                                                   "d'accidents graves, avec plus de fausses alertes. Il ne change "
                                                   "ni l'apprentissage ni l'AUC."),
        ("C (régression logistique)", "Petit C : poids retenus, modèle prudent. Grand C : poids plus libres. "
                                      f"Retenu : {m.C_LOGISTIQUE:g}."),
        ("alpha (régression linéaire)", "C'est l'inverse de C : plus alpha est grand, plus les poids sont retenus. "
                                        f"Retenu : {r.ALPHA_LINEAIRE:g}. Il change très peu les résultats."),
        ("Profondeur (arbre)", "Nombre maximal de questions à la suite. 0 = sans limite. Retenu : "
                               f"{m.PROFONDEUR_ARBRE} (grave ou pas), {r.PROFONDEUR_ARBRE} (score)."),
        ("Accidents minimum par groupe (arbre)", "Trop petit : l'arbre retient des cas particuliers au lieu de "
                                                 "règles générales (surapprentissage). Retenu : "
                                                 f"{m.MINIMUM_FEUILLE} (grave ou pas), {r.MINIMUM_FEUILLE} (score)."),
        ("Nombre d'arbres (forêt)", "Plus il y en a, plus la moyenne est stable, mais plus c'est long. Retenu : "
                                    f"{m.FORET_ARBRES}."),
        ("Accidents minimum par groupe (forêt)", f"Comme pour l'arbre. Retenu : {m.FORET_MINIMUM}."),
        ("Meilleurs réglages", "Ceux qui réussissent le mieux sur 2023 avec les 9 informations (programmes "
                               "regler.py et « regression.py regler »)."),
        ("Réglages de base", "Des réglages sans limite, proches de ceux de la bibliothèque scikit-learn quand on ne "
                             "précise rien."),
    ]),
    ("Les informations", [
        ("Les 9", "Département, commune, catégorie de route, vitesse autorisée, agglomération, type de collision, "
                  "moto, vélo, poids lourd."),
        ("Commune", "Il y en a trop pour les traiter une par une. Le modèle reçoit à la place la gravité moyenne "
                    "observée dans la commune de 2019 à 2022 (code INSEE dans le tableau d'exemples). Attention : une "
                    "valeur élevée peut aussi venir de la façon d'enregistrer les accidents."),
        ("Les 26", "Les 9, plus le moment, la route en détail, la météo et d'autres détails sur l'accident."),
        ("Avant", "Seulement ce qu'on connaît avant tout accident : lieu, moment, route et météo."),
        ("Vitesse autorisée", "La limite de la route, pas la vitesse réelle des véhicules."),
        ("Jamais utilisées", "Âge, équipement de sécurité, nombre de personnes, piéton : on ne les connaît qu'après "
                             "l'accident."),
    ]),
    ("Lire les résultats « grave ou pas »", [
        ("Bonnes rép.", "Part des accidents bien classés. Seule, elle trompe : la référence en a environ 64 % sans "
                        "rien repérer."),
        ("Graves repérés", "Parmi les accidents réellement graves, part annoncée « grave » (rappel)."),
        ("Alertes justes", "Parmi les annonces « grave », part réellement grave (précision)."),
        ("AUC", "On prend au hasard un accident grave et un non grave : chance que le grave ait la probabilité la plus "
                "haute. 0,5 = hasard, 1 = parfait. Ne dépend pas du seuil."),
        ("Graves manqués / Fausses alertes", "Graves annoncés « pas grave » / non graves annoncés « grave »."),
    ]),
    ("Lire les résultats « score de 0 à 2 »", [
        ("Le score", "Une note entre 0 et 2 (la régression linéaire peut sortir un peu de ces bornes, on affiche alors 0 ou 2). Plus elle est haute, plus le modèle juge l'accident dangereux."),
        ("Faible, moyen, élevé, très élevé", "Situe la note parmi toutes celles de 2023 : faible = moitié la plus "
                                             "basse, très élevé = les 10 % les plus hautes."),
        ("Les grands graphiques", "Un par modèle. Les accidents sont rangés par note puis coupés en 5 groupes "
                                  "égaux. Si le modèle est utile, la part d'hospitalisés et de tués augmente de 1 à 5."),
        ("Mortels retrouvés", "Sur 100 accidents mortels, combien sont dans les 10 % notés le plus haut. Au hasard : "
                              "10."),
        ("Expliqué (R²)", "Part des différences de gravité que le modèle explique. 0 % = pas mieux que la moyenne, "
                          "100 % = parfait."),
        ("Erreur (RMSE)", "Écart entre le score annoncé et le vrai, les grosses erreurs comptant plus. Plus bas, "
                          "mieux c'est. Elle a servi à choisir les réglages."),
        ("Note si léger / hospitalisé / tué", "Note moyenne donnée aux accidents qui valaient réellement 0, 1 ou 2. "
                                             "Elle doit monter de léger à tué."),
        ("Pourquoi pas de score proche de 2 ?", "Un tué reste rare (6 % des accidents) et imprévisible avec ces "
                                                "informations : le modèle annonce prudemment un score intermédiaire. "
                                                "Ce score sert à classer les accidents, pas à annoncer un décès."),
    ]),
    ("Questions qu'on peut nous poser", [
        ("Pourquoi deux méthodes ?", "La classification répond à une question simple (grave ou pas). La régression "
                                     "garde la gradation entre blessé hospitalisé et tué."),
        ("Pourquoi ne pas mélanger les années ?", "En situation réelle, on apprend sur le passé pour prévoir la "
                                                  "suite. Le découpage suit le temps."),
        ("Pourquoi l'apprentissage est-il si rapide ?", "Environ 200 000 accidents et 9 informations, c'est petit "
                                                        "pour un ordinateur, et les modèles sont simples."),
        ("Le modèle peut-il « tricher » ?", "Les informations connues après l'accident lui sont interdites, et le "
                                            "programme s'arrête si on essaie de les lui donner."),
        ("Peut-on s'en servir pour envoyer les secours ?", "Non : trop d'accidents graves sont manqués. C'est une "
                                                           "estimation du risque."),
    ]),
    ("Limites", [
        ("", "L'année 2023 a servi à choisir les informations et les réglages : ses scores sont un peu optimistes. "
             "Ceux de 2024 sont plus fiables."),
        ("", "La vitesse réelle et la violence du choc ne sont pas dans les données."),
        ("", "Le lieu pèse très lourd dans les prévisions."),
        ("", "Un lien observé n'est pas forcément une cause."),
    ]),
]

# ---- BULLES D'AIDE (survol avec la souris) ----
BULLES_VARIABLES = {
    "dep": "Numéro du département.",
    "com": "La commune, résumée par la gravité moyenne de ses accidents de 2019 à 2022.",
    "agg": "L'accident a-t-il eu lieu en agglomération ?",
    "int": "Type de carrefour, ou hors intersection.",
    "mois": "Mois de l'année.", "jour_semaine": "Du lundi au dimanche.", "heure": "Heure de 0 à 23.",
    "lum": "Jour, crépuscule, nuit avec ou sans éclairage.",
    "catr": "Autoroute, nationale, départementale, communale...",
    "vma": "Vitesse maximale autorisée à cet endroit.",
    "nbv": "Nombre de voies de circulation.", "surf": "Chaussée sèche, mouillée, verglacée...",
    "plan": "Ligne droite ou virage.", "prof": "Plat, pente ou sommet de côte.",
    "infra": "Pont, tunnel, voie réservée...",
    "atm": "Temps qu'il faisait, noté par les forces de l'ordre.",
    "pluie_mm": "Pluie mesurée par Météo-France à cette heure dans le département.",
    "temperature_c": "Température moyenne du département à cette heure.",
    "col": "Frontale, par l'arrière, par le côté, sans collision...",
    "situ": "Sur la chaussée, l'accotement, le trottoir...",
    "nb_vehicules": "Nombre de véhicules impliqués.",
    "obstacle_fixe": "Un véhicule a-t-il heurté un arbre, un mur, une glissière ?",
    "moto": "Au moins un deux-roues à moteur est impliqué.", "velo": "Au moins un vélo est impliqué.",
    "trottinette": "Au moins une trottinette est impliquée.",
    "poids_lourd": "Au moins un poids lourd est impliqué.",
}

BULLES_REGLAGES = {
    "seuil": "À partir de quelle probabilité annonce-t-on « grave » ? Plus bas = plus d'alertes.",
    "c": "Liberté des poids de la régression logistique. Petit = prudent.",
    "alpha": "Retenue des poids de la régression linéaire. Grand = prudent.",
    "profondeur": "Nombre maximal de questions à la suite dans l'arbre. 0 = sans limite.",
    "minimum": "Un groupe final de l'arbre ne peut pas contenir moins d'accidents que ce nombre.",
    "foret_arbres": "Nombre d'arbres dans la forêt. Plus il y en a, plus c'est long.",
    "foret_minimum": "Taille minimale d'un groupe dans chaque arbre de la forêt.",
}

BULLES_BOUTONS = {
    "Meilleurs réglages": "Remet les réglages retenus après nos essais.",
    "Réglages de base": "Aucune limite : pour voir ce que donne un modèle non réglé.",
    "Les 9": "Coche les 9 informations retenues.",
    "Les 26": "Coche toutes les informations disponibles.",
    "Avant": "Seulement ce qu'on connaît avant l'accident.",
    "Aucune": "Décoche tout, pour choisir vous-même.",
}

BULLES_COLONNES = {
    "Réalité": "Ce qui s'est vraiment passé.",
    "Régression": "Probabilité d'accident grave donnée par la régression logistique.",
    "Arbre": "La réponse de l'arbre pour cet accident.", "Forêt": "La réponse de la forêt pour cet accident.",
    "Linéaire": "Score donné par la régression linéaire.",
    "Modèle": "La méthode utilisée.", "Informations": "Ce qui a été donné au modèle.",
    "Réglages": "Les choix faits avant l'apprentissage. « Groupes de 50 » : au moins 50 accidents par groupe final.",
    "Seuil": "Probabilité à partir de laquelle on annonce « grave ».",
    "Bonnes rép.": "Part des accidents bien classés.",
    "Graves repérés": "Sur les accidents vraiment graves, part annoncée « grave ».",
    "Alertes justes": "Sur les annonces « grave », part vraiment grave.",
    "AUC": "Capacité à classer un grave au-dessus d'un non grave. 0,5 = hasard, 1 = parfait.",
    "Graves manqués": "Accidents graves annoncés « pas grave ».",
    "Fausses alertes": "Accidents non graves annoncés « grave ».",
    "Durée": "Temps d'apprentissage.",
    "Mortels retrouvés": "Sur 100 accidents mortels, combien sont dans les 10 % les mieux notés. Au hasard : 10.",
    "Expliqué (R²)": "0 % = pas mieux que la moyenne, 100 % = parfait.",
    "Erreur (RMSE)": "Écart au vrai score, les grosses erreurs comptant plus. Plus bas = mieux.",
    "Note si léger": "Score moyen annoncé aux accidents sans tué ni hospitalisé.",
    "Note si hospitalisé": "Score moyen annoncé aux accidents avec hospitalisé.",
    "Note si tué": "Score moyen annoncé aux accidents avec tué.",
}
