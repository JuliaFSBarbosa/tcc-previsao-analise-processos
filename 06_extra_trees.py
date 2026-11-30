from sklearn.ensemble import ExtraTreesClassifier

from comum import SEMENTE, avaliar

modelo = ExtraTreesClassifier(n_estimators=300, random_state=SEMENTE, n_jobs=-1)

avaliar('Extra Trees', modelo, 'extra_trees')
