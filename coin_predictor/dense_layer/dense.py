"""Dense layer implementation."""
import random

import ml_utils as utils
from act_func.interface import IActFunc
from ml_types import Matrix1d
from .interface import IDenseLayer


class Dense(IDenseLayer):
    """Dense layer implementation."""

    def __init__(self, input_size: int, output_size: int, act_func: IActFunc) -> None:
        if output_size == 0:
            raise ValueError("Node count cannot be 0!")
        if input_size == 0:
            raise ValueError("Weight count cannot be 0!")

        self._input_gradients = utils.create_matrix1d(input_size)
        self._output = utils.create_matrix1d(output_size)
        self._error = utils.create_matrix1d(output_size)
        self._bias = utils.create_matrix1d(output_size)
        self._weights = utils.create_matrix2d(output_size, input_size)
        self._act_func = act_func

        rand = random.Random()
        for i in range(output_size):
            self._bias[i] = rand.random() - 0.5
            for j in range(input_size):
                self._weights[i][j] = rand.random() - 0.5

    def input_size(self) -> int:
        return len(self._input_gradients)

    def output_size(self) -> int:
        return len(self._output)

    def output(self) -> Matrix1d:
        return self._output

    def input_gradients(self) -> Matrix1d:
        return self._input_gradients

    def feedforward(self, input_data: Matrix1d) -> bool:
        op = "feedforward in dense layer"
        if not utils.match_dimensions(self.input_size(), len(input_data), op):
            return False
        for i in range(self.output_size()):
            val = self._bias[i]
            for j in range(self.input_size()):
                val += self._weights[i][j] * input_data[j]
            self._output[i] = self._act_func.output(val)
        return True

    def backpropagate(self, output_gradients: Matrix1d) -> bool:
        op = "backpropagation in dense layer"
        if not utils.match_dimensions(self.output_size(), len(output_gradients), op):
            return False
        for i in range(self.output_size()):
            self._error[i] = output_gradients[i] * self._act_func.delta(self._output[i])
        utils.init_matrix1d(self._input_gradients)
        for i in range(self.input_size()):
            for j in range(self.output_size()):
                self._input_gradients[i] += output_gradients[j] * self._weights[j][i]
        return True

    def optimize(self, input_data: Matrix1d, learning_rate: float) -> bool:
        op = "optimization in dense layer"
        if (not utils.match_dimensions(self.input_size(), len(input_data), op)
                or not utils.check_learning_rate(learning_rate, op)):
            return False
        for i in range(self.output_size()):
            self._bias[i] += self._error[i] * learning_rate
            for j in range(self.input_size()):
                self._weights[i][j] += self._error[i] * learning_rate * input_data[j]
        return True
