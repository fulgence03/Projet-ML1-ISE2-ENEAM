# Projet-ML1---ISE2-ENEAM
# Classification Softmax sur la base Iris, from scratch

Classification des fleurs de la base **Iris** avec la **régression Softmax** codée de zéro, uniquement avec `numpy`.

Ce projet reprend la démarche d'un notebook de régression linéaire (modèle, fonction de coût, gradient, descente de gradient, puis regroupement dans une classe) et l'adapte à la classification à 3 classes.

> `scikit-learn` est utilisé **uniquement pour charger les données** Iris. Le modèle est entièrement codé à la main.



## La base de données

La base [Iris](https://archive.ics.uci.edu/dataset/53/iris) contient **150 fleurs** décrites par 4 variables :

- longueur et largeur du sépale (cm)
- longueur et largeur du pétale (cm)

Elles appartiennent à **3 espèces** : *setosa*, *versicolor* et *virginica* (50 fleurs chacune).

## Ce que fait le notebook

Le notebook est découpé en deux parties :

**Partie 1, avec des fonctions**
1. Chargement des données et visualisation des pétales.
2. Préparation : mélange, séparation **train (120) / test (30)**, standardisation (statistiques calculées sur le train uniquement), ajout d'une colonne de 1 pour l'intercept.
3. Encodage **one-hot** des classes (`0 → [1, 0, 0]`, etc.).
4. Modèle : scores `X @ theta` (avec `theta` de taille 5 × 3) transformés en probabilités par la fonction **softmax**.
5. Coût : **entropie croisée**. Gradient : `(1/m) · Xᵀ (Ŷ − Y)`.
6. Entraînement par **descente de gradient** (`alpha = 0.1`, 300 itérations), courbes du coût et de l'accuracy.
7. Évaluation sur le jeu de test et exemple de probabilités prédites.

**Partie 2, dans une classe**
La classe `softmax_regression` regroupe `model`, `cost_function`, `gradients`, `predict`, `accuracy` et `model_fit`.

## Résultats

Avec les paramètres par défaut du notebook, l'accuracy sur le jeu de test est d'environ **93 %**. La valeur exacte varie selon le tirage aléatoire du split et les hyperparamètres (`alpha`, nombre d'itérations).

## Installation

Prérequis : Python 3.9 ou plus récent.

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-utilisateur>/<nom-du-depot>.git
cd <nom-du-depot>

# 2. Créer et activer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows (cmd)

# 3. Installer les dépendances
pip install -r requirements.txt
```

## Utilisation

```bash
jupyter notebook
```

Ouvrir `softmax_classification_iris.ipynb` puis exécuter les cellules dans l'ordre (**Kernel → Restart & Run All**).


## Membres du groupe

ARILESSOU Irmine
ASSAH Ralph
ATAKOUN Fulgence
NABALOUM Jean Noël
TCHABOZIRE Emmanuel
