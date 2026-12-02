# Etapa 1: base, treino, registro e ficha do modelo de fraude

## O que é
O trabalho do Time de Modelagem para o modelo de **fraude na solicitação de crédito**. Do começo (uma base) até o
fim (uma **versão registrada** no MLflow, com a ficha anexada). Nada daqui coloca o modelo em produção.

É a mesma etapa do modelo de inadimplência (`mlops-modelo-cdc`), com outro problema de negócio.

## Os arquivos e para que servem

| Arquivo | Para que serve | O que acontece se faltar |
|---|---|---|
| `ficha_modelo.yaml` | Certidão do modelo: variáveis, períodos, definição do evento (fraude), dono do negócio e direção esperada de cada variável | A plataforma não sabe o que o modelo deveria fazer, e fica sem como testar o bom senso |
| `src/gerar_base.py` | Fabrica a base sintética (no lugar da consulta ao data lake) | Sem base não há treino |
| `src/treino.py` | Linha de montagem: lê a ficha, treina, mede, registra no MLflow | Cada pessoa treina de um jeito, sem registro nem rastro |
| `tests/test_treino.py` | Testes rápidos de ficha, divisão no tempo, métrica, taxa de fraude plausível e variáveis 0/1 | Erros bobos só aparecem depois do treino, ou em produção |
| `pytest.ini` | Mostra ao pytest onde está o código (`src/`) | Os testes não conseguem importar o código |
| `requirements.txt`, `.gitignore` | Ambiente reproduzível e o que não vai ao Git | Ver etapa 0 |

## Conceitos que aparecem

- **Safra:** o mês da solicitação. Serve para separar o passado (treino) do futuro (teste).
- **Fora do tempo (out-of-time):** treinar nas safras antigas e testar nas mais novas. Imita o uso real, em que o
  modelo é treinado com o passado e aplicado ao futuro.
- **Evento raro:** fraude é ~2% das solicitações. Com poucos casos, AUC e KS oscilam mais; a calibração e a faixa de
  maior risco ganham importância.
- **AUC, KS, Gini, Brier:** AUC e KS medem o quanto o score **separa** fraudes e legítimas; Gini é o AUC reescalado;
  Brier mede o erro das **probabilidades** (calibração).
- **Pipeline:** esteira (padronizar, depois prever). Quem usar o modelo passa dados brutos e a esteira cuida do resto.
- **Assinatura (signature):** os nomes e tipos de entrada e saída, gravados no registro. A API usa isso depois.
- **Registrar não é promover:** cada treino cria uma **nova versão** (1, 2, 3...). Só o gate decide qual vira `champion`.

## Por que assim (decisões e alternativas)

**A ficha é a fonte única das variáveis.** O `treino.py` lê a lista de variáveis da ficha; ela não aparece
"chumbada" no código. Alternativa: listar as variáveis dentro do script. Descartada: duas listas (script e documento)
saem de sincronia, e a plataforma acaba testando uma coisa diferente do que o modelo faz.

**Declarar a direção esperada na ficha.** "Dispositivo novo deve aumentar o risco de fraude" é conhecimento do
negócio. Quem sabe disso é a modelagem com Prevenção a Fraudes. O gate transforma isso em teste automático.

**Só variáveis da hora do pedido.** Nada que dependa da investigação de fraude (que acontece depois) pode entrar como
variável: seria vazamento de dados, e o modelo pareceria ótimo no teste e inútil em produção.

**Validação fora do tempo.** Alternativa: sortear 30% das linhas para teste. Descartada: vazamento de futuro e métrica
inflada.

**Gravar o hash do commit do Git na versão.** Liga o modelo ao código exato que o gerou. Auditoria precisa disso.

**Anexar a ficha ao registro do modelo.** O gate lê a ficha **daquela versão**, não a de hoje no repositório.

## Como rodar e testar

```powershell
cd C:\Users\leandro.souza\repos\mlops-modelo-fraude
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt

pytest -q                          # testes rápidos, sem MLflow
python src\gerar_base.py           # cria data\base_fraude.csv
python src\treino.py --sem-mlflow  # só olha as métricas
python src\treino.py               # registra no MLflow (servidor da etapa 0 de pé)
```
Confira no MLflow (`http://127.0.0.1:5001`): aba **Experiments** → `treino_fraude_solicitacao` → o run, com
métricas, tags e artefatos (`ficha_modelo.yaml`); aba **Models** → `modelo_fraude_solicitacao` → versão 1. Ele
aparece ao lado do `modelo_score_cdc_energia`: dois modelos, o mesmo servidor.

## Em produção
- A base vem de uma consulta ao data lake (Athena), cruzada com os casos de fraude confirmados pela Prevenção a Fraudes.
- O treino roda em um ambiente da empresa (pode ser agendado ou disparado por um PR).
- A ficha é revisada em PR pela modelagem e por Prevenção a Fraudes antes de a versão ser promovida.
- O hash do Git aponta para o repositório corporativo.

## Perguntas de defesa
1. Por que a divisão é por safra e não por sorteio?
2. Se o AUC de treino for 0,95 e o de teste 0,70, o que isso indica? (veja o gradient boosting no notebook)
3. Por que registrar um modelo não o coloca em produção?
4. Por que a lista de variáveis fica na ficha e não no código?
5. O que a assinatura do modelo protege quando a API for construída?
6. Por que a marca de fraude confirmada nunca pode virar variável de entrada?
