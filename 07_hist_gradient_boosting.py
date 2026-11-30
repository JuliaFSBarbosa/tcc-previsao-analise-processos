from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from comum import SEMENTE, avaliar

# este algoritmo não aceita matriz esparsa
modelo = Pipeline([
    ('densa', FunctionTransformer(lambda m: m.toarray(), accept_sparse=True)),
    ('hgb', HistGradientBoostingClassifier(random_state=SEMENTE)),
])

avaliar('HistGradientBoosting', modelo, 'hist_gradient_boosting')
