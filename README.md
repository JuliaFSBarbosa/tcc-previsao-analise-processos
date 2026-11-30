# Previsão do resultado da análise de processos judiciais

Código do Trabalho de Conclusão de Curso que compara classificadores supervisionados para prever
se um processo será aprovado ou negado, usando apenas as características disponíveis na chegada
do processo.

Os dados foram fornecidos já pseudonimizados (todas as variáveis são identificadores numéricos) e
**não fazem parte deste repositório**.

## Estrutura

| Arquivo | Descrição |
|---|---|
| `preparacao.py` | Codificação das variáveis (one-hot, assuntos multirrótulo e marcadores binários) |
| `comum.py` | Leitura do treino, validação cruzada estratificada (5 partições, semente 42) e métricas |
| `00_linha_de_base.py` | Referência que prevê sempre a classe mais frequente |
| `01_regressao_logistica.py` a `08_rede_neural_mlp.py` | Um script por classificador |
| `09_tabelas_por_fold.py` | Tabelas de desempenho por partição |
| `10_ajuste_limiar.py` | Ajuste do limiar de decisão com as probabilidades da validação cruzada |
| `11_faixas_confianca.py` | Acerto por faixa de certeza e verificação da calibração |
| `12_testar.py` | Avaliação final no conjunto de teste |

## Como executar

```bash
pip install -r requirements.txt
python 00_linha_de_base.py      # depois 01 a 08
python 09_tabelas_por_fold.py
python 10_ajuste_limiar.py
python 11_faixas_confianca.py
python 12_testar.py
```

Os scripts esperam os arquivos `dados/base_treinamento.csv` e `dados/base_teste.csv`
(separador `;`), com uma linha por processo e as colunas:

- `resultado`: 1 = aprovado, 0 = negado;
- `tribunal_id`, `classe_id`, `orgao_julgador_id`, `tipo_devedor_id`, `esfera_id`,
  `instancia_id`, `sistema_id`, `cliente_base`;
- `assunto_1` a `assunto_6`;
- `marcador_1` a `marcador_12` (0 ou 1).

Os resultados são gravados na pasta `resultados/`.
