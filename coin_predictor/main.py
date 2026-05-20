from data_generator.generator import DataGenerator
from game.game import Game
from neural_network.network import NNetwork


# Generera träningsdatan, träna modellen och starta spelet
def main() -> None:
    print("Generating training data...")
    generator = DataGenerator()
    data = generator.generate_data(2000)

    hidden_input = input("Hidden layer nodes [default 2]: ")
    hidden_nodes = int(hidden_input) if hidden_input else 2
    if hidden_nodes <= 0:
        raise ValueError("Hidden layer nodes must be a positive integer.")

    learning_rate_input = input("Learning rate [default 0.01]: ")
    learning_rate = float(learning_rate_input) if learning_rate_input else 0.01

    epochs_input = input("Epochs [default 1000]: ")
    epochs = int(epochs_input) if epochs_input else 1000

    model = NNetwork(hidden_nodes)
    model.train(data, epochs, learning_rate)

    print("Model trained. Starting game...")
    game = Game(model, generator)
    game.run()


if __name__ == "__main__":
    main()
