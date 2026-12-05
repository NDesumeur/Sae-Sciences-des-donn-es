"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Dessins de l'onglet « Graphiques » de l'application.
"""

MESURES = ["Bonnes réponses", "Graves repérés", "Alertes justes", "AUC"]
COULEURS = ["#b5b5b5", "#4a6274", "#b7834f", "#6f8a6a"]  # même ordre que ORDRE
ORDRE = ["Référence (jamais grave)", "Régression logistique", "Arbre de décision", "Forêt aléatoire"]
# Les quatre cas possibles, avec leur couleur
CAS = [("graves repérés", "#4a6274"), ("graves manqués", "#b7834f"), ("fausses alertes", "#e3cdb4"),
       ("non graves bien classés", "#dcdcdc")]


def dessiner(figure, resultats, sous_titre):
    """resultats : {nom du modèle: {"mesures": [4 parts entre 0 et 1], "cas": [4 nombres sur 100]}}"""
    figure.clear()
    noms = [n for n in ORDRE if n in resultats]
    haut, bas = figure.subplots(2, 1, height_ratios=[3, 2])

    largeur = 0.8 / len(noms)
    for i, nom in enumerate(noms):
        valeurs = resultats[nom]["mesures"]
        positions = [x + (i - (len(noms) - 1) / 2) * largeur for x in range(len(MESURES))]
        barres = haut.bar(positions, [v or 0 for v in valeurs], largeur, color=COULEURS[ORDRE.index(nom)], label=nom)
        textes = ["aucune\nalerte" if v is None else f"{v:.2f}" if j == 3 else f"{v:.0%}"
                  for j, v in enumerate(valeurs)]
        haut.bar_label(barres, labels=textes, padding=2, fontsize=8)
    haut.set_xticks(range(len(MESURES)), MESURES)
    haut.set_ylim(0, 1.15)
    haut.set_yticks([])
    haut.set_title(f"Comparaison des modèles ({sous_titre})", loc="left")
    haut.legend(frameon=False, ncols=len(noms), loc="upper left", fontsize=9)
    haut.spines[["top", "right", "left"]].set_visible(False)

    debut = [0] * len(noms)
    for j, (libelle, couleur) in enumerate(CAS):
        valeurs = [resultats[n]["cas"][j] for n in noms]
        barres = bas.barh(noms, valeurs, left=debut, color=couleur, label=libelle)
        bas.bar_label(barres, labels=[f"{v:.0f}" if v >= 3 else "" for v in valeurs], label_type="center",
                      color="white" if j < 2 else "black", fontsize=10)
        debut = [d + v for d, v in zip(debut, valeurs)]
    bas.invert_yaxis()
    bas.set_xlim(0, 100)
    bas.set_xticks([])
    bas.set_title("Sur 100 accidents de 2023 (nombres arrondis)", loc="left", pad=26)
    bas.legend(frameon=False, ncols=len(CAS), loc="lower left", bbox_to_anchor=(0, 1), fontsize=9)
    bas.spines[["top", "right", "bottom", "left"]].set_visible(False)
    bas.tick_params(left=False)
