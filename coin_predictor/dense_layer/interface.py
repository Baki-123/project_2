"""Dense layer interface."""
from abc import ABC, abstractmethod

from ml_types import Matrix1d


class IDenseLayer(ABC):
    """Dense layer interface."""

    @abstractmethod
    def input_size(self) -> int:
        """Get the input size of the layer."""

    @abstractmethod
    def output_size(self) -> int:
        """Get the output size of the layer."""

    @abstractmethod
    def output(self) -> Matrix1d:
        """Get the output of the layer."""

    @abstractmethod
    def input_gradients(self) -> Matrix1d:
        """Get the input gradients of the layer."""

    @abstractmethod
    def feedforward(self, input_data: Matrix1d) -> bool:
        """Perform feedforward operation."""

    @abstractmethod
    def backpropagate(self, output_gradients: Matrix1d) -> bool:
        """Perform backpropagation."""

    @abstractmethod
    def optimize(self, input_data: Matrix1d, learning_rate: float) -> bool:
        """Perform optimization."""
