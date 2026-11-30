from sklearn.ensemble import RandomForestClassifier

from comum import SEMENTE, avaliar

modelo = RandomForestClassifier(n_estimators=300, random_state=SEMENTE, n_jobs=-1)

avaliar('Random Forest', modelo, 'random_forest')
