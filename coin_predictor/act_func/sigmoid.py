import math
from .interface import IActFunc


# Sigmoid aktiveringsfunktion
class Sigmoid(IActFunc):

    # Räkna ut sigmoid av det givna värdet
    def output(self, value: float) -> float:
        return 1.0 / (1.0 + math.exp(-value))

    # Räkna ut sigmoidens delta för backpropagation
    def delta(self, value: float) -> float:
        return value * (1.0 - value)
