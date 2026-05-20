import time

from data_generator.interface import IDataGenerator
from game.interface import IGame
from neural_network.interface import INNetwork


# Myntkastningsspelet där en människa tävlar mot ett neuralt nätverk
class Game(IGame):

    # Initiera spelet med en modell och en datagenerator
    def __init__(self, model: INNetwork, generator: IDataGenerator) -> None:
        self._model = model
        self._generator = generator

    # Kör spelet
    def run(self) -> None:
        sequence = [self._generator.flip_coin(50) for _ in range(4)]

        human_score = 0
        model_score = 0
        round_number = 1

        while True:
            last_four = list(sequence[-4:])

            midpoint = self._generator.get_midpoint(last_four)
            actual_result = self._generator.flip_coin(midpoint)

            last_four_display = "[" + ",".join("H" if flip_result == 1.0 else "T" for flip_result in last_four) + "]"
            print(f"Round {round_number}: Human={human_score} PC={model_score} | Last 4: {last_four_display}")

            while True:
                guess = input("Your guess (H/T): ").strip().upper()
                if guess in ("H", "T"):
                    break
                print("Invalid input. Please enter H or T.")

            model_prediction = self._model.predict(last_four)
            print(f"Model guesses: {'H' if model_prediction == 1 else 'T'}")

            time.sleep(2)

            actual_display = "H" if actual_result == 1.0 else "T"
            print(f"Round {round_number}: Actual={actual_display}")

            if guess == actual_display:
                human_score += 1

            if model_prediction == int(actual_result):
                model_score += 1

            sequence.append(actual_result)

            if human_score >= 5 or model_score >= 5:
                break

            round_number += 1

        print()
        if human_score >= 5 and model_score >= 5:
            print("Draw!")
        elif human_score >= 5:
            print("You win!")
        else:
            print("Model wins!")