from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from preparacao import Preparar

SEMENTE = 42
PASTA = Path(__file__).resolve().parent
DADOS = PASTA / 'dados'
RESULTADOS = PASTA / 'resultados'
RESULTADOS.mkdir(exist_ok=True)

dados = pd.read_csv(DADOS / 'base_treinamento.csv', sep=';', low_memory=False)
X = dados
y = dados['resultado']  # 1 = aprovado, 0 = negado

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)

METRICAS = {
    'acuracia': 'accuracy',
    'roc_auc': 'roc_auc',
    'precisao_aprovado': make_scorer(precision_score, pos_label=1, zero_division=0),
    'recall_aprovado': make_scorer(recall_score, pos_label=1, zero_division=0),
    'f1_aprovado': make_scorer(f1_score, pos_label=1, zero_division=0),
    'precisao_negado': make_scorer(precision_score, pos_label=0, zero_division=0),
    'recall_negado': make_scorer(recall_score, pos_label=0, zero_division=0),  # especificidade
    'f1_negado': make_scorer(f1_score, pos_label=0, zero_division=0),
}

RESUMO = [('Acurácia', 'acuracia'), ('Precisão', 'precisao_aprovado'), ('Recall', 'recall_aprovado'),
          ('F1', 'f1_aprovado'), ('Especificidade', 'recall_negado'), ('ROC-AUC', 'roc_auc')]


def avaliar(nome, classificador, arquivo):
    # o pré-processamento fica dentro do pipeline e é reajustado em cada fold
    pipeline = Pipeline([('preparacao', Preparar()), ('modelo', classificador)])
    r = cross_validate(pipeline, X, y, cv=cv, scoring=METRICAS)

    folds = pd.DataFrame({m: r[f'test_{m}'] for m in METRICAS})
    folds.insert(0, 'fold', range(1, 6))
    folds.to_csv(RESULTADOS / f'folds_{arquivo}.csv', sep=';', index=False,
                 encoding='utf-8-sig', decimal=',')

    print(f'\n{nome} (validação cruzada, {len(y)} processos)')
    for rotulo, m in RESUMO:
        print(f'  {rotulo:<15} {r[f"test_{m}"].mean():.4f} ± {r[f"test_{m}"].std():.4f}')
    return folds


def modelo_escolhido():
    # regressão logística usada no ajuste do limiar, nas faixas de confiança e no teste
    return Pipeline([('preparacao', Preparar()),
                     ('modelo', LogisticRegression(max_iter=2000, solver='liblinear',
                                                   random_state=SEMENTE))])
