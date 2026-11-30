from sklearn.neural_network import MLPClassifier

from comum import SEMENTE, avaliar

modelo = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, early_stopping=True,
                       random_state=SEMENTE)

avaliar('Rede Neural MLP', modelo, 'rede_neural_mlp')
