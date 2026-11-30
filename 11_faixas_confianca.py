import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.model_selection import cross_val_predict

from comum import RESULTADOS, X, y, cv, modelo_escolhido

FAIXAS = ['50–60%', '60–70%', '70–80%', '80–90%', '90–100%']

prob = cross_val_predict(modelo_escolhido(), X, y, cv=cv, method='predict_proba')[:, 1]
y_real = y.to_numpy()

# certeza = probabilidade da classe prevista
previsto = np.where(prob >= 0.5, 'Aprovado', 'Negado')
certeza = np.where(prob >= 0.5, prob, 1 - prob)
acertou = previsto == np.where(y_real == 1, 'Aprovado', 'Negado')
faixa = pd.cut(certeza, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001], labels=FAIXAS, right=False)

tabela = (pd.DataFrame({'Previsão': previsto, 'Faixa': faixa, 'Acertou': acertou})
            .groupby(['Previsão', 'Faixa'], observed=False)
            .agg(Processos=('Acertou', 'size'), Acertos=('Acertou', 'sum')).reset_index())
tabela['% acerto'] = tabela['Acertos'] / tabela['Processos']
tabela.to_csv(RESULTADOS / 'faixas_confianca.csv', sep=';', index=False, encoding='utf-8-sig', decimal=',')
print(tabela.to_string(index=False))

# calibração: probabilidade média prevista x fração real de aprovados
fracao_real, prob_media = calibration_curve(y_real, prob, n_bins=10, strategy='quantile')
print(f'\nMaior diferença na calibração: {np.abs(fracao_real - prob_media).max() * 100:.1f} pontos')

aprov = tabela[tabela['Previsão'] == 'Aprovado'].set_index('Faixa').loc[FAIXAS]
neg = tabela[tabela['Previsão'] == 'Negado'].set_index('Faixa').loc[FAIXAS]
x = np.arange(len(FAIXAS))
larg = 0.29

fig, ax = plt.subplots(figsize=(12, 4.4))
for serie, desloc, cor, rotulo in [(aprov, -larg / 2 - 0.007, '#787878', 'Previsão de aprovação'),
                                   (neg, larg / 2 + 0.007, '#8f8f8f', 'Previsão de negação')]:
    acerto = serie['% acerto'] * 100
    ax.bar(x + desloc, acerto, larg, color=cor, label=rotulo, zorder=3)
    for xi, v in zip(x + desloc, acerto):
        ax.text(xi, 3, f'{v:.0f}%', ha='center', va='bottom', fontsize=11, color='white', fontweight='bold')
ax.plot(x, [55, 65, 75, 85, 95], color='#555555', ls='--', lw=1.8, marker='o', ms=6, zorder=4,
        label='Acerto esperado (centro da faixa)')
rotulos = [f'{f}\n{a:,} | {n:,} processos'.replace(',', '.')
           for f, a, n in zip(FAIXAS, aprov['Processos'], neg['Processos'])]
ax.set_xticks(x, rotulos, fontsize=11, color='#555555')
ax.set_xlabel('Certeza do modelo na decisão prevista', fontsize=12)
ax.set_ylim(0, 105)
ax.set_yticks([])
for lado in ('top', 'right', 'left'):
    ax.spines[lado].set_visible(False)
ax.tick_params(length=0)
ax.legend(loc='upper left', bbox_to_anchor=(0, 1.13), ncol=3, frameon=False, fontsize=11)
fig.savefig(RESULTADOS / 'grafico_faixas_confianca.png', dpi=200, bbox_inches='tight', facecolor='white')
