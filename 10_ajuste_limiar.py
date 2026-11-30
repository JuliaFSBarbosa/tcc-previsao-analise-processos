import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from comum import RESULTADOS, X, y, cv, modelo_escolhido

PRECISAO_ALVO = 0.75
LIMIARES = np.round(np.arange(0.20, 0.801, 0.01), 2)

# probabilidades fora da amostra: cada processo é previsto por um modelo que não o viu
prob = cross_val_predict(modelo_escolhido(), X, y, cv=cv, method='predict_proba')[:, 1]
y_real = y.to_numpy()

linhas = []
for limiar in LIMIARES:
    prev = prob >= limiar
    vp = int((prev & (y_real == 1)).sum())
    fp = int((prev & (y_real == 0)).sum())
    fn = int((~prev & (y_real == 1)).sum())
    vn = int((~prev & (y_real == 0)).sum())
    precisao = vp / (vp + fp) if vp + fp else np.nan
    recall = vp / (vp + fn)
    linhas.append({'Limiar': limiar, 'VP': vp, 'FP': fp, 'FN': fn, 'VN': vn,
                   'Acurácia': (vp + vn) / len(y_real), 'Precisão': precisao, 'Recall': recall,
                   'Especificidade': vn / (vn + fp),
                   'F1': 2 * precisao * recall / (precisao + recall) if vp else 0.0})
tabela = pd.DataFrame(linhas)
tabela.to_csv(RESULTADOS / 'limiares.csv', sep=';', index=False, encoding='utf-8-sig', decimal=',')

# menor limiar que atinge a precisão-alvo
padrao = tabela[np.isclose(tabela['Limiar'], 0.50)].iloc[0]
escolhido = tabela[tabela['Precisão'] >= PRECISAO_ALVO].iloc[0]
pd.DataFrame([padrao, escolhido], index=['Padrão', 'Escolhido']).to_csv(
    RESULTADOS / 'limiar_escolhido.csv', sep=';', index_label='Versão', encoding='utf-8-sig', decimal=',')

for nome, r in [('Padrão', padrao), ('Escolhido', escolhido)]:
    print(f"{nome:<10} limiar {r['Limiar']:.2f} | acurácia {r['Acurácia']:.3f} | precisão {r['Precisão']:.3f} "
          f"| recall {r['Recall']:.3f} | especificidade {r['Especificidade']:.3f} | FP {int(r['FP'])} | FN {int(r['FN'])}")
