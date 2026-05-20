from abc import ABC, abstractmethod


# Interface för myntkastningsspelet
class IGame(ABC):

    @abstractmethod
    # Kör spelet
    def run(self) -> None:
        ...