from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"

def train_ai(path="cars.csv"):
    cars = pd.read_csv(Path(__file__).parent / path)
    cars[TARGET] = 235.215 / cars["mpg"]
    X = cars[VARIABLES]
    y = cars[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    modele = LinearRegression()
    modele.fit(X_train, y_train)
    test = cars.loc[X_test.index]
    return modele, test


def read_propositions(text):
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError:
        return None
    if value > 0:
        return value
    return None


def compare(proposition_player, proposition_ai, real_value):
    error_player = abs(proposition_player - real_value)
    error_ai = abs(proposition_ai - real_value)
    if error_player < error_ai:
        return "player"
    if error_ai < error_player:
        return "ai"
    return "draw"


def play_game(modele, test, nb_rounds=5):
    # Tirage des voitures + compteurs
    cars = test.sample(nb_rounds)
    score_player = 0
    score_ai = 0
    errors_player = []
    errors_ai = []

    # Boucle sur les voitures
    for _, car in cars.iterrows():

        # Estimation du joueur
        print("\nVoiture :", car["car_name"])
        print("Poids :", car["weight"])
        print("Puissance :", car["horsepower"])
        print("Cylindres :", car["cylinders"])

        proposition_player = None
        while proposition_player is None:
            proposition_player = read_propositions(input("Ton estimation (L/100 km) : "))

        # Prédiction de l'IA
        proposition_ai = modele.predict(pd.DataFrame([car[VARIABLES]]))[0]

        # Comparaison, score, écarts, affichage
        real_value = car[TARGET]
        winner = compare(proposition_player, proposition_ai, real_value)

        if winner == "player":
            score_player += 1
        elif winner == "ai":
            score_ai += 1

        errors_player.append(abs(proposition_player - real_value))
        errors_ai.append(abs(proposition_ai - real_value))

        print("IA :", round(proposition_ai, 2))
        print("Vraie valeur :", round(real_value, 2))
        print("Point pour :", winner)

    # Bilan final
    print("\nScore : toi", score_player, "-", score_ai, "IA")
    print("Erreur moyenne joueur :", round(sum(errors_player) / len(errors_player), 2))
    print("Erreur moyenne IA :", round(sum(errors_ai) / len(errors_ai), 2))


if __name__ == "__main__":
    modele, test = train_ai()
    play_game(modele, test)