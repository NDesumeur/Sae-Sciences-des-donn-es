"""
SAÉ Sciences des données - Auteur : Nolan Desumeur
Application pour essayer les modèles : voir des accidents, choisir les réglages,
lancer l'apprentissage, comparer les résultats et comprendre ce qu'ils veulent dire.

LES ANNÉES
  2019 à 2022 : les modèles apprennent (ils voient la réponse)
  2023        : on les note et on choisit les réglages (onglets « Grave ou pas » et « Score »)
  2024        : test final, une année qui n'a servi à aucun choix

LES FICHIERS DE L'APPLICATION
  application.py     la fenêtre : boutons, tableaux, onglets (ce fichier)
  calculs.py         les calculs : entraîner les modèles et préparer les textes
  graphiques_appli.py  les dessins
  aide.py            tous les textes d'explication

PLAN DE CE FICHIER
  les réglages de l'affichage, puis A. les petits outils, B. un onglet d'essai, C. l'onglet du
  test final, D. la fenêtre, et enfin le programme principal.

Lancement : python application.py   (après nettoyer_explorer.py)
"""

import ctypes
import sys
import time
import tkinter as tk
import warnings
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox, ttk

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import aide
import bilan
import calculs
import modeliser as m
import regression as r
import test_final
from graphiques_appli import dessiner, dessiner_score

# sans effet : un onglet « Graphiques » n'a pas encore de taille tant qu'on ne l'a pas ouvert
warnings.filterwarnings("ignore", message="constrained_layout not applied")

# Couleurs : un seul bleu pour ce qui compte, des fonds très pâles pour repérer les lignes
ACCENT, ACCENT_SURVOL, DOUX, GRIS_TEXTE = "#2f5d80", "#244a67", "#f2f5f8", "#5c6670"
FONDS = {"grave": "#fbe9d8", "mortel": "#f6dada", "hospitalise": "#fbe9d8", "meilleur": "#e3efe4"}

# Textes affichés à la place des codes dans le tableau d'exemples
CODES = {
    "lum": {1: "jour", 2: "aube / crépuscule", 3: "nuit sans éclairage", 4: "nuit, éclairage éteint",
            5: "nuit éclairée"},
    "agg": {1: "hors agglo", 2: "en agglo"},
    "catr": {1: "autoroute", 2: "nationale", 3: "départementale", 4: "communale", 5: "hors réseau public",
             6: "parking", 7: "route métropolitaine", 9: "autre"},
    "col": {1: "frontale", 2: "par l'arrière", 3: "par le côté", 4: "en chaîne", 5: "multiple", 6: "autre",
            7: "sans collision"},
    "moto": {0: "non", 1: "oui"},
    "velo": {0: "non", 1: "oui"},
    "poids_lourd": {0: "non", 1: "oui"},
}

EXEMPLE = ["dep", "com", "catr", "vma", "agg", "col", "moto", "velo", "poids_lourd", "heure", "lum"]
LARGEURS_EXEMPLE = [90, 65, 130, 105, 90, 100, 45, 45, 75, 50, 130]

GROUPES = {
    "Lieu": ["dep", "com", "agg", "int"],
    "Moment": ["mois", "jour_semaine", "heure", "lum"],
    "Route": ["catr", "vma", "nbv", "surf", "plan", "prof", "infra"],
    "Météo": ["atm", "pluie_mm", "temperature_c"],
    "Accident": ["col", "situ", "nb_vehicules", "obstacle_fixe"],
    "Véhicules": ["moto", "velo", "trottinette", "poids_lourd"],
}

# Libellé et bornes de chaque réglage affiché
CHAMPS_COMMUNS = {
    "profondeur": ("Arbre : profondeur (0 = sans limite)", 0, 100, 1),
    "minimum": ("Arbre : accidents minimum par groupe", 1, 2000, 5),
    "foret_arbres": ("Forêt : nombre d'arbres", 10, 1000, 50),
    "foret_minimum": ("Forêt : accidents minimum par groupe", 1, 2000, 5),
}

# Tout ce qui diffère entre les deux onglets d'essai
CLASSIFICATION = {
    "calcul": calculs.classer,
    "dessin": dessiner,
    "modeles": ["Référence (jamais grave)", "Régression logistique", "Arbre de décision", "Forêt aléatoire"],
    "champs": {"seuil": ("Annoncer « grave » à partir de (%)", 1, 99, 5),
               "c": ("Régression logistique : C", 0.001, 10, 0.01), **CHAMPS_COMMUNS},
    "meilleurs": {"seuil": 50, "c": m.C_LOGISTIQUE, "profondeur": m.PROFONDEUR_ARBRE, "minimum": m.MINIMUM_FEUILLE,
                  "foret_arbres": m.FORET_ARBRES, "foret_minimum": m.FORET_MINIMUM},
    "base": {"seuil": 50, "c": 1.0, "profondeur": 0, "minimum": 1, "foret_arbres": 100, "foret_minimum": 1},
    "question": "La question : cet accident est-il grave (au moins un tué ou un hospitalisé) ?",
    "consignes": "1. Cliquez sur « Lancer les modèles » (les choix proposés sont les bons).   "
                 "2. Comparez « Réalité » avec les pourcentages : c'est la probabilité « grave » donnée par chaque "
                 "modèle.   3. Lisez les grands chiffres et le tableau en bas.",
    "apercu": ["Réalité", "Régression", "Arbre", "Forêt"],
    "largeurs_apercu": [110, 80, 55, 55],
    "colonnes": ["Modèle", "Informations", "Réglages", "Seuil", "Bonnes rép.", "Graves repérés", "Alertes justes",
                 "AUC", "Graves manqués", "Fausses alertes", "Durée"],
    "largeurs": [160, 90, 180, 45, 80, 100, 90, 50, 100, 100, 55],
}

REGRESSION = {
    "calcul": calculs.noter,
    "dessin": dessiner_score,
    "modeles": [r.REFERENCE, r.LINEAIRE, r.ARBRE, r.FORET],
    "champs": {"alpha": ("Régression linéaire : alpha", 0.01, 10000, 10), **CHAMPS_COMMUNS},
    "meilleurs": {"alpha": r.ALPHA_LINEAIRE, "profondeur": r.PROFONDEUR_ARBRE, "minimum": r.MINIMUM_FEUILLE,
                  "foret_arbres": r.FORET_ARBRES, "foret_minimum": r.FORET_MINIMUM},
    "base": {"alpha": 1.0, "profondeur": 0, "minimum": 1, "foret_arbres": 100, "foret_minimum": 1},
    "question": "La question : à quel point est-il grave ? 0 = ni tué ni hospitalisé, 1 = hospitalisé, 2 = tué.",
    "consignes": "1. Cliquez sur « Lancer les modèles ».   2. Comparez « Réalité » avec les scores : plus le score "
                 "est haut, plus le modèle juge l'accident dangereux.   3. Lisez les grands chiffres et le tableau en bas.",
    "apercu": ["Réalité", "Linéaire", "Arbre", "Forêt"],
    "largeurs_apercu": [130, 110, 110, 110],
    "colonnes": ["Modèle", "Informations", "Réglages", "Mortels retrouvés", "Expliqué (R²)", "Erreur (RMSE)",
                 "Note si léger", "Note si hospitalisé", "Note si tué", "Durée"],
    "largeurs": [165, 90, 180, 115, 90, 95, 90, 125, 80, 55],
}


# ---- A. PETITS OUTILS D'INTERFACE (apparence standard du système) ----

class Bulle:
    """Explication qui apparaît quand la souris reste sur un élément."""

    def __init__(self, widget, texte=None, colonnes=None):
        self.widget, self.texte, self.colonnes = widget, texte, colonnes
        self.fenetre = self.attente = self.sous_souris = None
        widget.bind("<Motion>", self.bouger, add="+")
        widget.bind("<Leave>", self.cacher, add="+")
        widget.bind("<ButtonPress>", self.cacher, add="+")

    def trouver(self, evenement):
        """Le texte sous la souris : celui de l'élément, ou celui du titre de colonne d'un tableau."""
        if self.colonnes is None:
            return self.texte
        if self.widget.identify_region(evenement.x, evenement.y) != "heading":
            return None
        colonne = self.widget.identify_column(evenement.x)
        return self.colonnes.get(self.widget.heading(colonne, "text"))

    def bouger(self, evenement):
        texte = self.trouver(evenement)
        if texte == self.sous_souris:
            return
        self.cacher()
        self.sous_souris = texte
        if texte:
            x, y = evenement.x_root + 14, evenement.y_root + 18
            self.attente = self.widget.after(400, self.montrer, texte, x, y)

    def montrer(self, texte, x, y):
        self.fenetre = tk.Toplevel(self.widget)
        self.fenetre.wm_overrideredirect(True)
        etiquette = ttk.Label(self.fenetre, text=texte, wraplength=360, relief="solid", borderwidth=1, padding=6)
        etiquette.pack()
        self.fenetre.update_idletasks()
        x = min(x, self.widget.winfo_screenwidth() - self.fenetre.winfo_reqwidth() - 8)
        self.fenetre.wm_geometry(f"+{x}+{y}")

    def cacher(self, _=None):
        if self.attente:
            self.widget.after_cancel(self.attente)
        if self.fenetre:
            self.fenetre.destroy()
        self.fenetre = self.attente = self.sous_souris = None


def habiller(fenetre, echelle):
    """Fond blanc, police unique et un peu d'air ; les cases et boutons restent ceux du système."""
    style = ttk.Style(fenetre)
    fenetre.configure(background="white")
    fenetre.option_add("*Font", ("Segoe UI", 10))
    style.configure(".", background="white", font=("Segoe UI", 10))
    style.configure("TNotebook", tabmargins=(8, 6, 8, 0))
    style.configure("TNotebook.Tab", padding=(int(14 * echelle), int(5 * echelle)))
    style.configure("TLabelframe", padding=8)
    style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"), foreground=ACCENT)
    style.configure("Treeview", rowheight=int(24 * echelle))
    style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))


def bouton_principal(parent, texte, commande):
    """Le bouton de l'action principale, en couleur."""
    bouton = tk.Button(parent, text=texte, command=commande, font=("Segoe UI", 11, "bold"), relief="flat",
                       borderwidth=0, background=ACCENT, foreground="white", activebackground=ACCENT_SURVOL,
                       activeforeground="white", disabledforeground="#c8d4de", cursor="hand2", padx=18, pady=6)
    bouton.bind("<Enter>", lambda _: bouton.configure(background=ACCENT_SURVOL), add="+")
    bouton.bind("<Leave>", lambda _: bouton.configure(background=ACCENT), add="+")
    return bouton


class Cartes:
    """Les chiffres clés en grand, avec leur explication dessous."""

    def __init__(self, parent):
        self.cadre = tk.Frame(parent, background="white")
        self.cadre.pack(fill="x", pady=(4, 0))

    def montrer(self, chiffres):
        for carte in self.cadre.winfo_children():
            carte.destroy()
        for i, (valeur, explication) in enumerate(chiffres):
            self.cadre.columnconfigure(i, weight=1, uniform="carte")
            carte = tk.Frame(self.cadre, background=DOUX, padx=12, pady=4)
            carte.grid(row=0, column=i, sticky="nsew", padx=(0, 8))
            tk.Label(carte, text=valeur, font=("Segoe UI", 18, "bold"), foreground=ACCENT, background=DOUX).pack(
                anchor="w")
            legende = tk.Label(carte, text=explication, font=("Segoe UI", 9), foreground=GRIS_TEXTE, background=DOUX,
                               justify="left", anchor="w")
            legende.pack(fill="x")
            legende.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(e.width - 4, 120)))


def colorer(table):
    for nom, fond in FONDS.items():
        table.tag_configure(nom, background=fond)


def paragraphe(parent, texte="", gras=False, **options):
    """Texte qui revient à la ligne selon la largeur disponible."""
    etiquette = ttk.Label(parent, text=texte, justify="left", **options)
    if gras:
        etiquette.configure(font=("Segoe UI", 10, "bold"))
    etiquette.pack(anchor="w", fill="x")
    etiquette.bind("<Configure>", lambda e: etiquette.configure(wraplength=max(e.width - 10, 200)))
    return etiquette


def tableau(parent, colonnes, largeurs, hauteur, echelle):
    cadre = ttk.Frame(parent)
    t = ttk.Treeview(cadre, columns=colonnes, show="headings", height=hauteur)
    for colonne, largeur in zip(colonnes, largeurs):
        t.heading(colonne, text=colonne)
        t.column(colonne, width=int(largeur * echelle), minwidth=int(largeur * echelle), anchor="center")
    barre = ttk.Scrollbar(cadre, orient="horizontal", command=t.xview)
    t.configure(xscrollcommand=barre.set)
    barre.pack(side="bottom", fill="x")
    t.pack(fill="both", expand=True)
    cadre.pack(fill="both", expand=True)
    colorer(t)
    Bulle(t, colonnes=aide.BULLES_COLONNES)
    return t


def zone_defilante(parent):
    """Cadre qui défile verticalement : rien n'est coupé sur un petit écran."""
    toile = tk.Canvas(parent, highlightthickness=0, borderwidth=0, background="white")
    barre = ttk.Scrollbar(parent, command=toile.yview)
    interieur = ttk.Frame(toile)
    toile.create_window(0, 0, window=interieur, anchor="nw")
    toile.configure(yscrollcommand=barre.set)

    def ajuster(_):
        toile.configure(scrollregion=toile.bbox("all"), width=interieur.winfo_reqwidth())

    def molette(evenement):
        if interieur.winfo_reqheight() > toile.winfo_height():
            toile.yview_scroll(-1 if evenement.delta > 0 else 1, "units")

    interieur.bind("<Configure>", ajuster)
    # la molette n'agit que lorsque la souris est sur ce cadre
    toile.bind("<Enter>", lambda e: toile.bind_all("<MouseWheel>", molette))
    toile.bind("<Leave>", lambda e: toile.unbind_all("<MouseWheel>"))
    barre.pack(side="right", fill="y")
    toile.pack(side="left", fill="both", expand=True)
    return interieur


def page_texte(parent, parties, echelle):
    """Page d'explications à lire, avec des titres."""
    cadre = ttk.Frame(parent)
    cadre.pack(fill="both", expand=True)
    texte = tk.Text(cadre, wrap="word", font=("Segoe UI", 10), borderwidth=0, background="white",
                    padx=int(24 * echelle), pady=int(12 * echelle), spacing1=2, spacing3=int(5 * echelle))
    barre = ttk.Scrollbar(cadre, command=texte.yview)
    texte.configure(yscrollcommand=barre.set)
    barre.pack(side="right", fill="y")
    texte.pack(fill="both", expand=True)
    texte.tag_configure("titre", font=("Segoe UI", 13, "bold"), foreground=ACCENT, spacing1=int(14 * echelle))
    texte.tag_configure("mot", font=("Segoe UI", 10, "bold"))
    for titre, lignes in parties:
        texte.insert("end", titre + "\n", "titre")
        for mot, explication in lignes:
            if mot:
                texte.insert("end", mot + " : ", "mot")
            texte.insert("end", explication + "\n")
    texte.configure(state="disabled")
    return texte


# ---- B. UN ONGLET D'ESSAI (classification ou régression) ----

class Essai:
    def __init__(self, appli, parent, onglet_graphiques, tache):
        self.appli, self.tache = appli, tache
        self.validation = appli.validation
        self.previsions = {}
        echelle = appli.echelle

        # Graphiques
        self.onglet_graphiques = onglet_graphiques
        self.figure = Figure(dpi=100 * echelle, layout="constrained")
        self.figure.text(0.5, 0.5, "Lancez d'abord les modèles dans l'onglet d'essai juste avant.", ha="center")
        self.dessin = FigureCanvasTkAgg(self.figure, master=onglet_graphiques)
        self.dessin.get_tk_widget().pack(fill="both", expand=True)

        bandeau = ttk.Frame(parent, padding=(8, 6, 8, 0))
        bandeau.pack(fill="x")
        paragraphe(bandeau, tache["question"], gras=True, foreground=ACCENT)
        paragraphe(bandeau, tache["consignes"])

        colonne_gauche = ttk.Frame(parent, padding=(8, 8, 0, 4))
        colonne_gauche.pack(side="left", fill="y")
        self.bouton = bouton_principal(colonne_gauche, "▶  Lancer les modèles", self.lancer)
        self.bouton.pack(side="bottom", fill="x", pady=(6, 0))
        Bulle(self.bouton, "Entraîne les modèles cochés sur 2019-2022, puis les teste sur 2023.")
        gauche = zone_defilante(colonne_gauche)

        zone = ttk.LabelFrame(gauche, text="Modèles et réglages", padding=8)
        zone.pack(fill="x")
        self.modeles = {}
        for i, nom in enumerate(tache["modeles"]):
            self.modeles[nom] = tk.BooleanVar(value=True)
            ttk.Checkbutton(zone, text=nom, variable=self.modeles[nom]).grid(row=i, column=0, columnspan=2, sticky="w")
        self.reglages = {cle: (tk.DoubleVar if isinstance(valeur, float) else tk.IntVar)()
                         for cle, valeur in tache["meilleurs"].items()}
        debut = len(self.modeles)
        for i, (cle, (texte, bas, haut, pas)) in enumerate(tache["champs"].items(), start=debut):
            etiquette = ttk.Label(zone, text=texte)
            etiquette.grid(row=i, column=0, sticky="w", padx=(0, 8), pady=1)
            champ = ttk.Spinbox(zone, textvariable=self.reglages[cle], from_=bas, to=haut, increment=pas, width=7)
            champ.grid(row=i, column=1)
            Bulle(etiquette, aide.BULLES_REGLAGES[cle])
            Bulle(champ, aide.BULLES_REGLAGES[cle])
        # les « from_ » des Spinbox remplacent la valeur de départ : on la remet
        self.regler(tache["meilleurs"])
        boutons = ttk.Frame(zone)
        boutons.grid(row=debut + len(tache["champs"]), column=0, columnspan=2, sticky="w", pady=(6, 0))
        for texte, choix in [("Meilleurs réglages", tache["meilleurs"]), ("Réglages de base", tache["base"])]:
            bouton = ttk.Button(boutons, text=texte, command=lambda c=choix: self.regler(c))
            bouton.pack(side="left", padx=(0, 4))
            Bulle(bouton, aide.BULLES_BOUTONS[texte])

        zone = ttk.LabelFrame(gauche, text="Informations données aux modèles", padding=8)
        zone.pack(fill="x", pady=(8, 0))
        boutons = ttk.Frame(zone)
        boutons.pack(anchor="w")
        for texte, choix in [("Les 9", m.ESSENTIEL), ("Les 26", m.TOUTES), ("Avant", calculs.VARIABLES_AVANT),
                             ("Aucune", [])]:
            bouton = ttk.Button(boutons, text=texte, width=9, command=lambda c=choix: self.cocher(c))
            bouton.pack(side="left", padx=(0, 2))
            Bulle(bouton, aide.BULLES_BOUTONS[texte])
        cases = ttk.Frame(zone)
        cases.pack(anchor="w")
        colonnes = [ttk.Frame(cases), ttk.Frame(cases)]
        for colonne in colonnes:
            colonne.pack(side="left", anchor="n", padx=(0, 14))
        self.variables = {}
        for i, (groupe, liste) in enumerate(GROUPES.items()):
            colonne = colonnes[i % 2]
            ttk.Label(colonne, text=groupe + " :").pack(anchor="w", pady=(6, 0))
            for variable in liste:
                self.variables[variable] = tk.BooleanVar(value=variable in m.ESSENTIEL)
                case = ttk.Checkbutton(colonne, text=calculs.NOMS[variable], variable=self.variables[variable])
                case.pack(anchor="w")
                Bulle(case, aide.BULLES_VARIABLES[variable])

        droite = ttk.Frame(parent, padding=8)
        droite.pack(side="left", fill="both", expand=True)

        zone = ttk.LabelFrame(droite, text="Exemples d'accidents de 2023 (jamais vus à l'apprentissage)", padding=8)
        zone.pack(fill="x")
        bouton = ttk.Button(zone, text="Voir d'autres accidents", command=self.nouveaux_exemples)
        bouton.pack(anchor="w", pady=(0, 6))
        Bulle(bouton, "Tire 8 autres accidents au sort. Relancez ensuite les modèles pour avoir leurs réponses.")
        # la réalité et les réponses d'abord, pour qu'elles restent visibles sans faire défiler
        titres = tache["apercu"] + [calculs.NOMS[c] for c in EXEMPLE]
        self.table_exemples = tableau(zone, titres, tache["largeurs_apercu"] + LARGEURS_EXEMPLE,
                                      6 if parent.winfo_screenheight() / echelle >= 900 else 4, echelle)

        zone = ttk.LabelFrame(droite, text="Résultats sur tous les accidents de 2023 (chaque lancement ajoute des "
                                           "lignes)", padding=8)
        zone.pack(fill="both", expand=True, pady=(8, 0))
        self.cartes = Cartes(zone)
        boutons = ttk.Frame(zone)
        boutons.pack(anchor="w", pady=6)
        ttk.Button(boutons, text="Voir les graphiques",
                   command=lambda: appli.onglets.select(onglet_graphiques)).pack(side="left")
        ttk.Button(boutons, text="Vider le tableau",
                   command=lambda: self.table.delete(*self.table.get_children())).pack(side="left", padx=4)
        self.resume = ttk.Label(boutons, text="Pas encore de résultat : cliquez sur « Lancer les modèles ».",
                                font=("Segoe UI", 10, "bold"))
        self.resume.pack(side="left", padx=10)
        Bulle(self.resume, "La ligne verte du tableau est le meilleur modèle du dernier lancement.")
        self.table = tableau(zone, tache["colonnes"], tache["largeurs"], 4, echelle)

        self.nouveaux_exemples()

    def nouveaux_exemples(self):
        if self.tache is REGRESSION:
            # les tués sont rares : on en montre toujours, sinon on ne verrait presque jamais un « 2 »
            niveaux = r.score(self.validation)
            self.exemples = pd.concat([self.validation[niveaux == niveau].sample(2)
                                       for niveau in (0, 1, 2)]).sample(frac=1)
        else:
            self.exemples = self.validation.sample(6)
        self.previsions = {}  # elles concernaient les anciens exemples
        self.afficher_exemples()

    def afficher_exemples(self):
        self.table_exemples.delete(*self.table_exemples.get_children())
        for i, (_, ligne) in enumerate(self.exemples.iterrows()):
            if self.tache is REGRESSION:
                niveau = ligne["grave"] + ligne["mortel"]
                valeurs, fond = [calculs.NIVEAUX[niveau]], ["", "hospitalise", "mortel"][niveau]
            else:
                valeurs = ["GRAVE" if ligne["grave"] else "pas grave"]
                fond = "grave" if ligne["grave"] else ""
            valeurs += [self.previsions[n][i] if n in self.previsions else "à lancer" for n in self.tache["modeles"][1:]]
            valeurs += [CODES[c].get(ligne[c], ligne[c]) if c in CODES else ligne[c] for c in EXEMPLE]
            self.table_exemples.insert("", "end", values=valeurs, tags=(fond,))

    def cocher(self, choix):
        for variable, case in self.variables.items():
            case.set(variable in choix)

    def regler(self, reglages):
        for cle, valeur in reglages.items():
            self.reglages[cle].set(valeur)

    def lancer(self):
        variables = calculs.ordonner([v for v, case in self.variables.items() if case.get()])
        choisis = [n for n, case in self.modeles.items() if case.get()]
        try:
            reglages = {cle: variable.get() for cle, variable in self.reglages.items()}
        except tk.TclError:
            return messagebox.showwarning("Réglage", "Les réglages doivent être des nombres.")
        if not variables or not choisis:
            return messagebox.showwarning("Réglage", "Cochez au moins une information et un modèle.")
        hors_bornes = [f"{texte} (de {bas} à {haut})" for cle, (texte, bas, haut, _) in self.tache["champs"].items()
                       if not bas <= reglages[cle] <= haut]
        if hors_bornes:
            return messagebox.showwarning("Réglage", "Valeur hors limites : " + ", ".join(hors_bornes))
        genre = ("meilleurs réglages" if reglages == self.tache["meilleurs"] else
                 "réglages de base" if reglages == self.tache["base"] else "réglages personnalisés")
        sous_titre = f"informations : {calculs.decrire(variables)}, {genre}"
        if "seuil" in reglages:
            sous_titre += f", seuil {reglages['seuil']} %"
        exemples = self.exemples

        def finir(resultat):
            lignes, previsions, dessins, resume, chiffres = resultat
            self.tache["dessin"](self.figure, dessins, sous_titre)
            self.dessin.draw_idle()
            for ancienne in self.table.get_children():
                self.table.item(ancienne, tags=())
            meilleur = resume.rsplit(" : ", 1)[-1].rstrip(".")
            for ligne in lignes:
                tags = ("meilleur",) if ligne[0] == meilleur else ()
                self.table.see(self.table.insert("", "end", values=ligne, tags=tags))
            self.resume.configure(text=resume)
            self.cartes.montrer(chiffres)
            if exemples is self.exemples:
                self.previsions = previsions
                self.afficher_exemples()

        self.appli.executer(lambda suivre: self.tache["calcul"](self.appli.apprentissage, self.validation, exemples,
                                                               variables, choisis, reglages, suivre),
                            choisis, finir)


# ---- C. ONGLET TEST FINAL ----

class TestFinal:
    """Un tableau par question : chaque ligne est une mesure, chaque colonne un modèle. La dernière colonne
    rappelle le résultat de la forêt sur 2023, pour voir si 2024 est vraiment moins bon."""

    def __init__(self, appli, parent):
        self.appli = appli
        self.test = appli.df[appli.df["an"] == test_final.ANNEE_TEST]
        cadre = ttk.Frame(parent, padding=(12, 4))
        cadre.pack(fill="both", expand=True)
        paragraphe(cadre, "Le vrai examen : que valent les modèles sur une année complètement neuve ?", gras=True)
        paragraphe(cadre, "2019 à 2022 : les modèles apprennent.   2023 : on a choisi avec elle les informations et les "
                          f"réglages.   {test_final.ANNEE_TEST} ({len(self.test)} accidents) : mise de côté, elle n'a "
                          "servi à aucun choix. On applique les modèles tels quels et on ne change plus rien ensuite.")
        self.bouton = bouton_principal(cadre, "▶  Lancer le test final", self.lancer)
        self.bouton.pack(anchor="w", pady=2)
        Bulle(self.bouton, "Entraîne les modèles retenus sur 2019-2022 et les teste sur 2024, puis sur 2023.")
        self.resume = paragraphe(cadre, "", gras=True)

        largeurs = [250, 110, 130, 100, 100, 130]
        zone = ttk.LabelFrame(cadre, text="Grave ou pas", padding=2)
        zone.pack(fill="x", pady=(2, 0))
        self.classement = tableau(zone, ["Ce qu'on mesure en 2024", "Sans modèle", "Rég. logistique", "Arbre", "Forêt",
                                         "Forêt en 2023"], largeurs, 4, appli.echelle)
        zone = ttk.LabelFrame(cadre, text="Score de 0 à 2", padding=2)
        zone.pack(fill="x", pady=(2, 0))
        self.notes = tableau(zone, ["Ce qu'on mesure en 2024", "Sans modèle", "Rég. linéaire", "Arbre", "Forêt",
                                    "Forêt en 2023"], largeurs, 3, appli.echelle)

    def lancer(self):
        appli = self.appli

        def travail(suivre):
            suivre(0, "test sur 2024")
            en_2024 = test_final.tester(appli.apprentissage, self.test)
            suivre(1, "rappel sur 2023")
            return en_2024, test_final.tester(appli.apprentissage, appli.validation)

        appli.executer(travail, ["test sur 2024", "rappel sur 2023"], self.afficher)

    def afficher(self, resultats):
        (classement, notes), (classement_2023, notes_2023) = resultats
        foret, avant = classement.loc["Forêt aléatoire"], classement_2023.loc["Forêt aléatoire"]
        score, score_avant = notes.loc[r.FORET], notes_2023.loc[r.FORET]

        def sur_100(v):
            return f"{v * 100:.0f}"

        def remplir(table, lignes, tous, rappel):
            table.delete(*table.get_children())
            for titre, cle, forme in lignes:
                table.insert("", "end", values=[titre, *[forme(v[cle]) for _, v in tous.iterrows()],
                                                forme(rappel[cle])])

        remplir(self.classement, [
            ("Accidents bien classés, sur 100", "bonnes réponses", sur_100),
            ("Accidents graves repérés, sur 100", "graves repérés", sur_100),
            ("Alertes « grave » exactes, sur 100", "alertes justes", lambda v: sur_100(v) if v else "aucune alerte"),
            ("Note AUC (0,5 = hasard, 1 = parfait)", "AUC", calculs.virgule),
        ], classement, avant)
        remplir(self.notes, [
            ("Accidents mortels retrouvés, sur 100", "mortels dans les 10 % les mieux notés", sur_100),
            ("Différences de gravité expliquées (R²)", "R²", lambda v: f"{v:.0%}"),
            ("Erreur sur la note (plus bas = mieux)", "RMSE", calculs.virgule),
        ], notes, score_avant)

        ecart = avant["AUC"] - foret["AUC"]
        verdict = ("L'écart avec 2023 est petit : le modèle marche aussi sur une année qu'il n'a jamais vue."
                   if ecart < 0.03 else "L'écart avec 2023 est net : les résultats de 2023 étaient trop flatteurs.")
        self.resume.configure(text=(
            f"En {test_final.ANNEE_TEST}, la forêt repère {sur_100(foret['graves repérés'])} accidents graves sur 100 "
            f"(en 2023 : {sur_100(avant['graves repérés'])}) et sa note AUC est {calculs.virgule(foret['AUC'])} "
            f"(en 2023 : {calculs.virgule(avant['AUC'])}). {verdict}"))


# ---- ONGLET BILAN : toutes les méthodes notées dans un seul tableau ----

class Bilan:
    def __init__(self, appli, parent):
        self.appli = appli
        self.test = appli.df[appli.df["an"] == test_final.ANNEE_TEST]
        cadre = ttk.Frame(parent, padding=(12, 4))
        cadre.pack(fill="both", expand=True)
        paragraphe(cadre, "Quelle méthode est la meilleure ?", gras=True)
        paragraphe(cadre, "Résultats sur 5 : mesurés sur 2024 (5 = le meilleur, 0 = pas mieux que sans modèle).   "
                          "Simplicité sur 5 : notre jugement.   Rapidité sur 5 : temps mesuré.\n"
                          "Note sur 20 = 2 x Résultats + Simplicité + Rapidité. La colonne « Mesure » donne la valeur "
                          "brute : AUC (plus haut = mieux) ou RMSE (plus bas = mieux).")
        self.bouton = bouton_principal(cadre, "▶  Noter les méthodes", self.lancer)
        self.bouton.pack(anchor="w", pady=4)
        self.resume = paragraphe(cadre, "", gras=True)
        self.table = tableau(cadre, ["Question", "Méthode", "Mesure", "2023", "2024", "Résultats /5", "Simplicité /5",
                                     "Rapidité /5", "Note /20"],
                             [110, 190, 75, 70, 70, 100, 100, 95, 80], 9, appli.echelle)

    def lancer(self):
        appli = self.appli
        appli.executer(lambda suivre: (suivre(0, "les 8 méthodes"),
                                       bilan.evaluer(appli.apprentissage, appli.validation, self.test))[1],
                       ["les 8 méthodes"], self.afficher)

    def afficher(self, lignes):
        self.table.delete(*self.table.get_children())
        notes = [x for x in lignes if x["note"] is not None]
        performante = max(notes, key=lambda x: (x["résultats"], x["famille"] == "Grave ou pas"))
        complete = max(notes, key=lambda x: x["note"])
        for x, valeurs in zip(lignes, bilan.tableau_texte(lignes)[1:]):
            self.table.insert("", "end", values=valeurs, tags=("meilleur",) if x is complete else ())
        self.resume.configure(text=(
            f"Meilleure note globale (ligne verte) : {complete['méthode']}. Meilleurs résultats bruts : les forêts, "
            "mais de très peu ; elles sont plus difficiles à expliquer." if performante["méthode"].startswith("Forêt")
            else f"Meilleure note globale (ligne verte) : {complete['méthode']}."))


# ---- D. LA FENÊTRE ----

class Application:
    def __init__(self, fenetre, df):
        self.fenetre, self.df = fenetre, df
        self.apprentissage = df[df["an"].isin(m.ANNEES_APPRENTISSAGE)]
        self.validation = df[df["an"] == m.ANNEE_VALIDATION]
        self.calcul = ThreadPoolExecutor(max_workers=1)
        fenetre.title("Gravité des accidents de la route")
        self.echelle = echelle = fenetre.winfo_fpixels("1i") / 96
        habiller(fenetre, echelle)
        fenetre.geometry(f"{int(1250 * echelle)}x{int(700 * echelle)}")

        # Barre d'avancement, en bas de la fenêtre
        pied = ttk.Frame(fenetre, padding=(8, 4))
        pied.pack(side="bottom", fill="x")
        self.avancement = ttk.Progressbar(pied, length=int(260 * echelle), mode="determinate")
        self.avancement.pack(side="left")
        self.etat = ttk.Label(pied, text=f"Prêt. Apprentissage : {len(self.apprentissage)} accidents (2019-2022). "
                                         f"Comparaison : {len(self.validation)} accidents (2023).")
        self.etat.pack(side="left", padx=8)

        entete = tk.Frame(fenetre, background=ACCENT, padx=16, pady=6)
        entete.pack(side="top", fill="x")
        tk.Label(entete, text="Gravité des accidents de la route", font=("Segoe UI", 15, "bold"), background=ACCENT,
                 foreground="white").pack(side="left")

        self.onglets = ttk.Notebook(fenetre)
        self.onglets.pack(fill="both", expand=True, padx=4, pady=(4, 0))
        self.pages = {}
        for titre in ["Commencer ici", "Grave ou pas", "Graphiques (grave)", "Score de 0 à 2", "Graphiques (score)",
                      "Test final 2024", "Bilan", "Comprendre"]:
            self.pages[titre] = ttk.Frame(self.onglets)
            self.onglets.add(self.pages[titre], text=f"  {titre}  ")

        accueil = self.pages["Commencer ici"]
        boutons = ttk.Frame(accueil, padding=(24, 10, 24, 0))
        boutons.pack(fill="x")
        for texte, page in [("Essayer « grave ou pas »", "Grave ou pas"), ("Essayer le score", "Score de 0 à 2"),
                            ("Voir le test final", "Test final 2024")]:
            ttk.Button(boutons, text=texte, command=lambda p=page: self.onglets.select(self.pages[p])).pack(
                side="left", padx=(0, 6), ipady=3)
        self.guide = page_texte(accueil, aide.GUIDE, echelle)

        self.classification = Essai(self, self.pages["Grave ou pas"], self.pages["Graphiques (grave)"], CLASSIFICATION)
        self.regression = Essai(self, self.pages["Score de 0 à 2"], self.pages["Graphiques (score)"], REGRESSION)
        self.test_final = TestFinal(self, self.pages["Test final 2024"])
        self.bilan = Bilan(self, self.pages["Bilan"])
        self.texte_aide = page_texte(self.pages["Comprendre"], aide.PARTIES, echelle)
        self.lanceurs = [self.classification.bouton, self.regression.bouton, self.test_final.bouton,
                         self.bilan.bouton]

    def occupee(self):
        return str(self.lanceurs[0]["state"]) == "disabled"

    def executer(self, travail, etapes, finir):
        """Lance un calcul à côté de la fenêtre, qui reste utilisable. travail reçoit une fonction pour dire
        où il en est ; seule la fenêtre touche à l'affichage."""
        for bouton in self.lanceurs:
            bouton.configure(state="disabled")
        self.avancement.configure(maximum=len(etapes), value=0)
        self.etape = (0, etapes[0])
        tache = self.calcul.submit(travail, lambda i, nom: setattr(self, "etape", (i, nom)))
        self.attendre(tache, len(etapes), time.time(), finir)

    def attendre(self, tache, total, debut, finir):
        if not tache.done():
            fait, nom = self.etape
            self.avancement["value"] = fait
            self.etat.config(text=f"Apprentissage : {nom} ({fait + 1} sur {total}), {time.time() - debut:.0f} s")
            return self.fenetre.after(100, self.attendre, tache, total, debut, finir)
        for bouton in self.lanceurs:
            bouton.configure(state="normal")
        if tache.exception():
            self.etat.config(text="Échec.")
            return messagebox.showerror("Erreur", str(tache.exception()))
        finir(tache.result())
        self.avancement["value"] = total
        self.etat.config(text=f"Terminé en {time.time() - debut:.0f} s.")


# ---- PROGRAMME PRINCIPAL ----

def charger_avec_barre(fenetre):
    fenetre.title("Gravité des accidents")
    habiller(fenetre, fenetre.winfo_fpixels("1i") / 96)
    cadre = ttk.Frame(fenetre, padding=24)
    cadre.pack()
    texte = ttk.Label(cadre, text="Lecture des données : 0 %")
    texte.pack(anchor="w")
    barre = ttk.Progressbar(cadre, length=360, maximum=1)
    barre.pack(pady=6)

    def suivre(part):
        barre["value"] = part
        texte.config(text=f"Lecture des données : {part:.0%}")
        fenetre.update()

    fenetre.update()
    df = calculs.charger(suivre)
    cadre.destroy()
    return df


def main():
    print("Script écrit par Nolan Desumeur")
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # texte net sur les écrans agrandis
    fenetre = tk.Tk()
    Application(fenetre, charger_avec_barre(fenetre))
    if sys.platform == "win32":
        fenetre.state("zoomed")
    fenetre.mainloop()


if __name__ == "__main__":
    main()
