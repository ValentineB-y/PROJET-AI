#jour 1

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


cars = pd.read_csv(r"C:\Users\Amney\Documents\loueiy_plateforme\projet\B1\juste conso\cars.csv")

# Conversion des mesures américaines
cars["conso_l100km"] = 235.215 / cars["mpg"]
cars["poids_kg"] = cars["weight"] * 0.453592
cars["cylindree_cm3"] = cars["displacement"] * 16.387

# Résumé général
print(cars[["conso_l100km", "poids_kg"]].describe())

# Voitures les plus économes et gourmandes
tri_conso = cars.sort_values("conso_l100km")

print("Plus économe :")
print(tri_conso[["car_name", "conso_l100km"]].head(1))

print("Plus gourmande :")
print(tri_conso[["car_name", "conso_l100km"]].tail(1))

#On charge le fichier CSV dans Python avec pandas.
#Ensuite, on convertit les chiffres américains en chiffres français (les litres aux 100 km, les kilos et les cm3) en créant de nouvelles colonnes.
#On utilise describe() pour calculer automatiquement les moyennes demandées.
#Pour finir, on trie toutes les voitures de la plus petite consommation à la plus grande avec sort_values().
#Comme tout est bien rangé dans l'ordre, il suffit de prendre la première ligne avec head(1) pour avoir la plus économe,
#et la dernière ligne avec tail(1) pour avoir la plus gourmande.

# Graphique 1 : Poids
plt.scatter(cars["poids_kg"], cars["conso_l100km"])
plt.xlabel("Weight (kg)")
plt.ylabel("Consommation (L/100 km)")
plt.show()

# Graphique 2 : Puissance
plt.scatter(cars["horsepower"], cars["conso_l100km"])
plt.xlabel("Puissance (ch)")
plt.ylabel("Consommation (L/100 km)")
plt.show()

# Graphique 3 : Cylindrée
plt.scatter(cars["displacement"], cars["conso_l100km"])
plt.xlabel("Cylindrée")
plt.ylabel("Consommation (L/100 km)")
plt.show()

#On utilise matplotlib pour dessiner des nuages de points et voir le lien entre la consommation et trois critères : le poids, la puissance et la cylindrée.
#Pour chaque graphique, plt.scatter() place les points, xlabel et ylabel nomment les axes, et plt.show() affiche le dessin à l'écran.

#jour 2

# Étape 1 : Échantillon de 50 voitures
sample = cars.sample(50, random_state=42)
weight = (sample["poids_kg"] / 1000).tolist()
conso = sample["conso_l100km"].tolist()

# Étape 2 : Fonctions de prédiction et d'erreur moyenne
def predict(a, b, weight):
    return a * weight + b

def mean_errors(a, b, weight, conso):
    total = 0
    for i in range(len(weight)):
        pred = predict(a, b, weight[i])
        total += abs(pred - conso[i])
    return total / len(weight)

print("Test predict :", round(predict(8, 0, 1.356), 3))
print("Erreur (0, 0) :", round(mean_errors(0, 0, weight, conso), 2))
print("Erreur (5, 2) :", round(mean_errors(5, 2, weight, conso), 2))
print("Erreur (8, 0) :", round(mean_errors(8, 0, weight, conso), 2))

# Étape 3 : Essais à la main
print("Essai main (9, -0.5) :", round(mean_errors(9, -0.5, weight, conso), 2))

# Étape 4 : Recherche automatique de la meilleure droite
def squared_errors(a, b, weight, conso):
    total = 0
    for i in range(len(weight)):
        pred = predict(a, b, weight[i])
        total += (pred - conso[i]) ** 2
    return total / len(weight)

print("Test squared (8, 0) :", round(squared_errors(8, 0, weight, conso), 2))
print("Test squared (5, 2) :", round(squared_errors(5, 2, weight, conso), 2))

best_error = None
best_a = 0
best_b = 0

for i in range(0, 201):
    a = i / 10
    for j in range(-100, 101):
        b = j / 10
        error = squared_errors(a, b, weight, conso)
        if best_error is None or error < best_error:
            best_error = error
            best_a = a
            best_b = b

print("Meilleure droite :", best_a, best_b, round(best_error, 2))
print("Erreur moyenne finale :", round(mean_errors(best_a, best_b, weight, conso), 2))

#On prend 50 voitures au hasard pour entraîner notre modèle simple (une droite y = a * x + b).
#predict() calcule la consommation estimée, et mean_errors() mesure de combien de litres on se trompe en moyenne.
#squared_errors() fait pareil mais met les écarts au carré pour punir davantage les grosses erreurs.
#Les deux boucles for testent des milliers de combinaisons de a et b pour garder automatiquement celle qui fait le moins d'erreurs.

#jour 3

# Étape 1 : Retrouver la droite avec scikit-learn
X50 = sample[["poids_kg"]] / 1000
y50 = sample["conso_l100km"]

modele50 = LinearRegression()
modele50.fit(X50, y50)
print("\nDroite scikit-learn :", round(modele50.coef_[0], 2), round(modele50.intercept_, 2))

# Étape 2 : Séparer entraînement (80 %) et test (20 %)
X = cars[["poids_kg"]]
y = cars["conso_l100km"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Tailles train / test :", len(X_train), len(X_test))

# Étape 3 : Apprendre puis mesurer
modele = LinearRegression()
modele.fit(X_train, y_train)
predictions = modele.predict(X_test)
print("Erreur moyenne (1 variable) :", round(mean_absolute_error(y_test, predictions), 2))

mean_pred = [y_train.mean()] * len(y_test)
print("Erreur moyenne (moyenne simple) :", round(mean_absolute_error(y_test, mean_pred), 2))

# Étape 4 : Passer à trois variables
VARIABLES = ["poids_kg", "horsepower", "cylindree_cm3"]
X3 = cars[VARIABLES]

X3_train, X3_test, y3_train, y3_test = train_test_split(X3, y, test_size=0.2, random_state=42)

modele3 = LinearRegression()
modele3.fit(X3_train, y3_train)
predictions3 = modele3.predict(X3_test)

print("Coefficients 3 variables :", dict(zip(VARIABLES, modele3.coef_)))
print("Erreur moyenne (3 variables) :", round(mean_absolute_error(y3_test, predictions3), 2))

# Étape 5 : Prédire une voiture
car = pd.DataFrame([[1356, 86, 3277]], columns=VARIABLES)
print("Prédiction voiture :", round(modele3.predict(car)[0], 2))

#On utilise la bibliothèque scikit-learn qui trouve la meilleure droite toute seule avec fit(), là où on la cherchait avec des boucles au jour 2.
#On sépare les données en deux parties (80 % pour entraîner l'IA et 20 % pour la tester sur des voitures qu'elle ne connaît pas).
#On mesure son erreur moyenne avec mean_absolute_error() et on la compare à une IA qui prédirait toujours la moyenne : la nôtre se trompe environ deux fois et demie moins.
#Ensuite on refait la même chose avec trois critères (poids, puissance, cylindrée) au lieu d'un seul, et l'erreur ne baisse presque pas.
#Enfin, on utilise predict() pour estimer la consommation d'une nouvelle voiture.