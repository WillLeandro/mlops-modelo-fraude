## O que mudou e por quê

<!-- Em 2 ou 3 linhas: o que você mudou e qual problema isso resolve. -->

**Tipo de mudança** (marque com x):
- [ ] Variável nova ou removida
- [ ] Mudança no treino (algoritmo, parâmetros, período)
- [ ] Mudança só na ficha do modelo
- [ ] Correção de erro
- [ ] Outro: ___

## Resultado esperado

Rode `python src/treino.py --sem-mlflow` e preencha com os números do teste fora do tempo:

| Métrica | Antes (champion) | Depois (esta mudança) |
|---|---|---|
| AUC | | |
| KS | | |
| Taxa de fraude prevista × observada | | |
| AUC treino − AUC teste | | |

<!-- Se usou o notebook (notebooks/01_exploracao_e_treino.ipynb), diga o que ele mostrou que justificou a mudança. -->

---

## ✅ Checklist de quem abriu o PR

- [ ] `pytest -q` passou na minha máquina
- [ ] Atualizei a `ficha_modelo.yaml` (variáveis, sentido esperado, períodos) se algo disso mudou
- [ ] Toda variável nova foi **calculada com a data do pedido**, só com informação disponível naquele momento
- [ ] Não há senha, chave, caminho de produção nem dado de cliente no código
- [ ] O resultado esperado acima passaria nos mínimos do Gate do modelo de fraude (definidos com Prevenção a Fraudes)

## 👤 Checklist de quem revisa

O CI já confere o que é mecânico. A revisão é para o que exige **julgamento**:

- [ ] **Vazamento:** as variáveis novas foram calculadas com a data do pedido? Nenhuma usa o resultado da investigação de fraude?
- [ ] **Ficha:** o sentido esperado e as variáveis fazem sentido para o negócio? (o Gate confia na ficha)
- [ ] **Resultado:** a melhora é real ou pequena demais para justificar a mudança? A distância entre treino e teste continua pequena?
- [ ] **Segurança:** nada de senha, chave, caminho de produção ou dado de cliente no código
- [ ] **Clareza:** dá para entender o que mudou e por quê, sem precisar perguntar ao autor

**Decisão do revisor:** aprovar · pedir ajustes · recusar (explique nos comentários)

> Lembrete: aprovar este PR **não** coloca o modelo em produção. Depois do merge, o `treino.py` registra uma nova
> versão no MLflow, e ela ainda passa pelo Gate e por uma aprovação com nome na plataforma.
