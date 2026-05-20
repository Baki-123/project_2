from abc import ABC, abstractmethod


# Interface för ett neuralt nätverk för myntkastsspelet
class INNetwork(ABC):

    @abstractmethod
    # Gissa nästa myntkast baserat på de senaste fyra kasten
    def predict(self, inputs: list) -> int:
        ...

    @abstractmethod
    # Träna nätverket med ett dataset av tidigare kast
    def train(self, data: list, epochs: int, learning_rate: float) -> None:
        ...