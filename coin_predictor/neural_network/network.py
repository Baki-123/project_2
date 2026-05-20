import random

from act_func.sigmoid import Sigmoid
from dense_layer.dense import Dense
from ml_utils import check_epoch_count, check_learning_rate
from .interface import INNetwork


# Implementation av en modell med ett dolt lager som gissar nästa myntkast
class NNetwork(INNetwork):

    # Skapa nätverket med dolda lager och utdatalager
    def __init__(self, hidden_nodes: int):
        self._hidden = Dense(4, hidden_nodes, Sigmoid())
        self._output = Dense(hidden_nodes, 1, Sigmoid())

    # Gissa nästa myntkast baserat på de senaste fyra kasten
    def predict(self, inputs: list) -> int:
        self._feedforward(inputs)
        return 1 if self._output.output()[0] >= 0.5 else 0

    # Träna nätverket med ett dataset av tidigare kast
    def train(self, data: list, epochs: int, learning_rate: float) -> None:
        if not check_epoch_count(epochs, "training"):
            return
        if not check_learning_rate(learning_rate, "training"):
            return

        for epoch in range(1, epochs + 1):
            random.shuffle(data)

            for inputs, target in data:
                self._feedforward(inputs)
                self._backpropagate(target)
                self._optimize(inputs, learning_rate)

            if epoch % 10 == 0:
                correct_count = 0
                for inputs, target in data:
                    self._feedforward(inputs)
                    predicted = 1 if self._output.output()[0] >= 0.5 else 0
                    if predicted == target:
                        correct_count += 1
                accuracy = correct_count / len(data) * 100.0
                print(f"Epoch {epoch}/{epochs} | Accuracy: {accuracy:.1f}%")

        correct_count = 0
        for inputs, target in data:
            self._feedforward(inputs)
            predicted = 1 if self._output.output()[0] >= 0.5 else 0
            if predicted == target:
                correct_count += 1
        final_accuracy = correct_count / len(data) * 100.0
        print(f"Final accuracy on training data: {final_accuracy:.1f}%")

    def _feedforward(self, inputs: list) -> None:
        self._hidden.feedforward(inputs)
        self._output.feedforward(self._hidden.output())

    def _backpropagate(self, target: float) -> None:
        out = self._output.output()
        self._output.backpropagate([target - out[0]])
        self._hidden.backpropagate(self._output.input_gradients())

    def _optimize(self, inputs: list, learning_rate: float) -> None:
        self._output.optimize(self._hidden.output(), learning_rate)
        self._hidden.optimize(inputs, learning_rate)
