from sklearn.linear_model import LogisticRegression

from comum import SEMENTE, avaliar

modelo = LogisticRegression(max_iter=2000, solver='liblinear', random_state=SEMENTE)

avaliar('Regressão Logística', modelo, 'regressao_logistica')
