import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, MultiLabelBinarizer

CATEGORICAS = ['tribunal_id', 'classe_id', 'orgao_julgador_id', 'tipo_devedor_id',
               'esfera_id', 'instancia_id', 'sistema_id', 'cliente_base']
ASSUNTOS = [f'assunto_{i}' for i in range(1, 7)]
MARCADORES = [f'marcador_{i}' for i in range(1, 13)]


def normalizar_assunto(valor):
    if pd.isna(valor):
        return None
    texto = str(valor).strip()
    if not texto or texto.lower() in ('nan', 'none', '<na>'):
        return None
    return texto[:-2] if texto.endswith('.0') and texto[:-2].isdigit() else texto


class Preparar(BaseEstimator, TransformerMixin):
    # one-hot nas categóricas, multirrótulo nos assuntos e marcadores 0/1

    def _assuntos(self, X):
        return [sorted(set(filter(None, (normalizar_assunto(v) for v in linha))))
                for linha in X[ASSUNTOS].itertuples(index=False, name=None)]

    def fit(self, X, y=None):
        self.encoder_ = OneHotEncoder(handle_unknown='ignore')
        self.encoder_.fit(X[CATEGORICAS].fillna('AUSENTE').astype(str))
        self.mlb_ = MultiLabelBinarizer(sparse_output=True)
        self.mlb_.fit(self._assuntos(X))
        return self

    def transform(self, X):
        categoricas = self.encoder_.transform(X[CATEGORICAS].fillna('AUSENTE').astype(str))
        conhecidos = set(self.mlb_.classes_)
        # assuntos que não apareceram no treino são ignorados
        assuntos = self.mlb_.transform([[a for a in grupo if a in conhecidos]
                                        for grupo in self._assuntos(X)])
        marcadores = X[MARCADORES].apply(pd.to_numeric, errors='coerce').fillna(0).clip(0, 1)
        return hstack([categoricas, assuntos, csr_matrix(marcadores.to_numpy())], format='csr')
