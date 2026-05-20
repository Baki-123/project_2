from abc import ABC, abstractmethod


# Interface för den viktade myntkastaren
class IDataGenerator(ABC):

    # Flippa ett mynt och ge heads eller tails baserat på ett mittenvärde
    @abstractmethod
    def flip_coin(self, midpoint: int) -> float:
        ...

    # Bestäm mittenvärdet för nästa kast baserat på de senaste fyra kasten
    @abstractmethod
    def get_midpoint(self, last_four: list) -> int:
        ...

    # Generera ett dataset av viktade myntkast
    @abstractmethod
    def generate_data(self, number_of_flips: int) -> list:
        ...