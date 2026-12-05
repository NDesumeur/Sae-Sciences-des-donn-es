"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Textes de l'onglet « Comprendre » de l'application. Modifiables sans toucher au reste.
"""

import modeliser as m

# (titre de partie, [(mot mis en gras ou "", explication)])
PARTIES = [
    ("La question posée", [
        ("", "Un accident sera-t-il grave, c'est-à-dire fera-t-il au moins un tué ou un hospitalisé ? Il y a deux "
             "réponses possibles : c'est une classification."),
        ("", "Les modèles apprennent sur les accidents de 2019 à 2022. On les teste sur ceux de 2023, qu'ils n'ont "
             "jamais vus. L'année 2024 est gardée pour un test final, une seule fois."),
        ("", "Chaque modèle donne une probabilité entre 0 et 100 %. On annonce « grave » quand elle atteint le seuil."),
    ]),
    ("Les modèles", [
        ("Référence (jamais grave)", "Répond toujours « pas grave », la réponse la plus fréquente. Elle ne regarde "
                                     "aucune information : c'est le score minimum à battre."),
        ("Régression logistique", "Donne un poids à chaque valeur d'une information (par exemple « route "
                                  "départementale »). Elle additionne les poids de l'accident et transforme le total "
                                  "en probabilité. Poids positif : vers « grave ». Poids négatif : vers « pas grave ». "
                                  "Malgré son nom, elle sert à classer."),
        ("Arbre de décision", "Pose des questions oui/non à la suite, par exemple « la commune a-t-elle plus "
                              "d'accidents graves que la moyenne ? ». À la fin, l'accident arrive dans un groupe ; la probabilité est la part "
                              "d'accidents graves de ce groupe pendant l'apprentissage."),
        ("Forêt aléatoire", "Construit beaucoup d'arbres, chacun sur un tirage différent des accidents et des "
                            "informations, puis fait la moyenne de leurs probabilités. Plus stable qu'un arbre seul."),
    ]),
    ("Les réglages", [
        ("Seuil (annoncer « grave » à partir de)", "Plus bas : on repère plus d'accidents graves, mais avec plus de "
                                                   "fausses alertes. Plus haut : l'inverse. Il ne change ni "
                                                   "l'apprentissage ni l'AUC."),
        ("C (régression)", "Limite la taille des poids. Petit C : poids retenus, modèle plus prudent. Grand C : "
                           f"poids plus libres. Valeur retenue : {m.C_LOGISTIQUE:g}. Ici il change très peu les "
                           "résultats."),
        ("Profondeur (arbre)", "Nombre maximal de questions à la suite. Petite : arbre lisible mais grossier. Grande : "
                               "arbre précis mais impossible à lire. 0 = sans limite. "
                               f"Valeur retenue : {m.PROFONDEUR_ARBRE}."),
        ("Accidents minimum par groupe (arbre)", "Un groupe final ne peut pas contenir moins d'accidents que ce nombre. "
                                                 "Trop petit : l'arbre retient des cas particuliers au lieu de règles "
                                                 f"générales (surapprentissage). Valeur retenue : {m.MINIMUM_FEUILLE}."),
        ("Nombre d'arbres (forêt)", "Plus il y en a, plus la moyenne est stable, mais plus c'est long. Valeur retenue : "
                                    f"{m.FORET_ARBRES}."),
        ("Accidents minimum par groupe (forêt)", "Comme pour l'arbre, appliqué à chaque arbre de la forêt. Valeur "
                                                 f"retenue : {m.FORET_MINIMUM}."),
        ("Meilleurs réglages", "Ceux qui donnent la meilleure AUC sur 2023 avec les 9 informations (programme "
                               "regler.py)."),
        ("Réglages de base", "Ceux de la bibliothèque scikit-learn quand on ne précise rien."),
    ]),
    ("Les informations", [
        ("Les 9", "Département, commune, catégorie de route, vitesse autorisée, agglomération, type de collision, "
                  "moto, vélo, poids lourd."),
        ("Commune", "Il y en a trop pour les traiter une par une. Le modèle reçoit à la place la part d'accidents graves "
                    "observée dans la commune de 2019 à 2022 (code INSEE dans le tableau d'exemples). Attention : une "
                    "part élevée peut aussi venir de la façon d'enregistrer les accidents."),
        ("Les 26", "Les 9, plus le moment, la route en détail, la météo et d'autres détails sur l'accident."),
        ("Avant", "Seulement ce qu'on connaît avant tout accident : lieu, moment, route et météo."),
        ("Vitesse autorisée", "La limite de la route, pas la vitesse réelle des véhicules."),
        ("Jamais utilisées", "Âge, équipement de sécurité, nombre de personnes, piéton : on ne les connaît qu'après "
                             "l'accident."),
    ]),
    ("Lire le tableau de résultats", [
        ("Bonnes rép.", "Part des accidents bien classés. Seule, elle trompe : la référence en a environ 64 % sans "
                        "rien repérer."),
        ("Repérés", "Parmi les accidents réellement graves, part annoncée « grave » (rappel)."),
        ("Alertes justes", "Parmi les annonces « grave », part réellement grave (précision)."),
        ("AUC", "On prend au hasard un accident grave et un non grave : chance que le grave ait la probabilité la plus "
                "haute. 0,5 = hasard, 1 = parfait. Ne dépend pas du seuil."),
        ("Manqués", "Nombre d'accidents graves annoncés « pas grave »."),
        ("Fausses al.", "Nombre d'accidents non graves annoncés « grave »."),
        ("Réglages", "Pour la régression : C. Pour l'arbre : profondeur / minimum par groupe."),
    ]),
    ("Les graphiques", [
        ("", "Ils montrent le dernier lancement."),
        ("En haut", "Les quatre mesures, modèle par modèle. L'AUC est notée de 0 à 1."),
        ("En bas", "Ce que devient un groupe de 100 accidents : graves repérés, graves manqués, fausses alertes et "
                   "non graves bien classés."),
    ]),
    ("Limites", [
        ("", "L'année 2023 a servi à choisir les informations et les réglages : ses scores sont un peu optimistes."),
        ("", "La vitesse réelle et la violence du choc ne sont pas dans les données."),
        ("", "Un lien observé n'est pas forcément une cause."),
    ]),
]
