import random
from .interface import IDataGenerator


# Implementation av den viktade myntkastaren
class DataGenerator(IDataGenerator):

    # Flippa ett mynt och ge heads eller tails baserat på ett mittenvärde
    def flip_coin(self, midpoint: int) -> float:
        random_number = random.randint(0, 99)
        return 1.0 if random_number < midpoint else 0.0

    # Bestäm mittenvärdet för nästa kast baserat på de senaste fyra kasten
    def get_midpoint(self, last_four: list) -> int:
        if last_four[0] == last_four[1] == last_four[2] == last_four[3]:
            return 75
        if last_four.count(0.0) == 3:
            return 10
        if last_four == [1.0, 0.0, 1.0, 0.0] or last_four == [0.0, 1.0, 0.0, 1.0]:
            return 75
        return 50

    # Generera ett dataset av viktade myntkast
    def generate_data(self, number_of_flips: int = 100000) -> list:
        sequence = [self.flip_coin(50) for _ in range(4)]

        dataset = []
        for _ in range(number_of_flips):
            last_four = list(sequence[-4:])
            midpoint = self.get_midpoint(last_four)
            result = self.flip_coin(midpoint)
            dataset.append((last_four, result))
            sequence.append(result)

        return dataset