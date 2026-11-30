import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from comum import DADOS, RESULTADOS, X, y, modelo_escolhido

# rodar uma única vez, depois de definidos o modelo e o limiar (scripts 00 a 11)
teste = pd.read_csv(DADOS / 'base_teste.csv', sep=';', low_memory=False)
y_teste = teste['resultado'].to_numpy()

escolha = pd.read_csv(RESULTADOS / 'limiar_escolhido.csv', sep=';', decimal=',', encoding='utf-8-sig')
LIMIAR = float(escolha['Limiar'].iloc[1])

modelo = modelo_escolhido().fit(X, y)
prob = modelo.predict_proba(teste)[:, 1]


def metricas(limiar):
    prev = prob >= limiar
    vp = int((prev & (y_teste == 1)).sum())
    fp = int((prev & (y_teste == 0)).sum())
    fn = int((~prev & (y_teste == 1)).sum())
    vn = int((~prev & (y_teste == 0)).sum())
    precisao = vp / (vp + fp) if vp + fp else np.nan
    recall = vp / (vp + fn)
    return {'Limiar': limiar, 'Acurácia': (vp + vn) / len(y_teste), 'Precisão': precisao,
            'Recall': recall, 'Especificidade': vn / (vn + fp),
            'F1': 2 * precisao * recall / (precisao + recall) if vp else 0.0,
            'ROC-AUC': roc_auc_score(y_teste, prob), 'VP': vp, 'FP': fp, 'FN': fn, 'VN': vn}


resumo = pd.DataFrame([metricas(0.50), metricas(LIMIAR)], index=['Padrão', 'Escolhido'])
resumo.to_csv(RESULTADOS / 'teste_metricas.csv', sep=';', index_label='Limiar usado',
              encoding='utf-8-sig', decimal=',')
print(f'Teste: {len(y_teste)} processos | negar tudo acertaria {(y_teste == 0).mean():.3f}')
print(resumo.round(4).to_string())
