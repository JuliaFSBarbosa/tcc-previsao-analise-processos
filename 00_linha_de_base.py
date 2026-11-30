from sklearn.dummy import DummyClassifier

from comum import avaliar

# referência: prevê sempre a classe mais frequente (negado)
modelo = DummyClassifier(strategy='most_frequent')

avaliar('Linha de base', modelo, 'linha_de_base')
