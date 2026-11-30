from sklearn.tree import DecisionTreeClassifier

from comum import SEMENTE, avaliar

modelo = DecisionTreeClassifier(random_state=SEMENTE)

avaliar('Árvore de Decisão', modelo, 'arvore_decisao')
