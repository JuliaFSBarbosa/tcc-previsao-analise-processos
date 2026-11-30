import pandas as pd

from comum import RESULTADOS

ALGORITMOS = {'Linha de base': 'linha_de_base', 'Regressão Logística': 'regressao_logistica',
              'SVM Linear': 'svm_linear', 'Naive Bayes': 'naive_bayes',
              'Árvore de Decisão': 'arvore_decisao', 'Random Forest': 'random_forest',
              'Extra Trees': 'extra_trees', 'HistGradientBoosting': 'hist_gradient_boosting',
              'Rede Neural MLP': 'rede_neural_mlp'}
FOLDS = [f'Fold {k}' for k in range(1, 6)]


def ler(arquivo):
    return pd.read_csv(RESULTADOS / f'folds_{arquivo}.csv', sep=';', decimal=',', encoding='utf-8-sig')


# regressão logística: precisão, recall e F1 de cada classe por fold
rl = ler('regressao_logistica')
linhas = []
for classe, suf in [('Aprovado (1)', 'aprovado'), ('Negado (0)', 'negado')]:
    for metrica, col in [('P', 'precisao'), ('R', 'recall'), ('F1', 'f1')]:
        linhas.append([classe, metrica] + list(rl[f'{col}_{suf}']))
for metrica, col in [('P', 'precisao'), ('R', 'recall'), ('F1', 'f1')]:
    linhas.append(['Média', metrica] + list((rl[f'{col}_aprovado'] + rl[f'{col}_negado']) / 2))
linhas.append(['Acurácia', '-'] + list(rl['acuracia']))
linhas.append(['ROC-AUC', '-'] + list(rl['roc_auc']))
tabela = pd.DataFrame(linhas, columns=['Linha', 'Métrica'] + FOLDS)
tabela['Média'] = tabela[FOLDS].mean(axis=1)
tabela.round(4).to_csv(RESULTADOS / 'tabela_folds_regressao_logistica.csv', sep=';', index=False,
                       encoding='utf-8-sig', decimal=',')

# todos os algoritmos: métricas principais por fold
linhas = []
for nome, arquivo in ALGORITMOS.items():
    f = ler(arquivo)
    for rotulo, col in [('Acurácia', 'acuracia'), ('Precisão', 'precisao_aprovado'),
                        ('Recall', 'recall_aprovado'), ('F1', 'f1_aprovado'),
                        ('Especificidade', 'recall_negado'), ('ROC-AUC', 'roc_auc')]:
        linhas.append([nome, rotulo] + list(f[col]) + [f[col].mean(), f[col].std(ddof=0)])
resumo = pd.DataFrame(linhas, columns=['Algoritmo', 'Métrica'] + FOLDS + ['Média', 'Desvio padrão'])
resumo.round(4).to_csv(RESULTADOS / 'tabela_folds_algoritmos.csv', sep=';', index=False,
                       encoding='utf-8-sig', decimal=',')

print('Tabelas salvas em resultados/')
