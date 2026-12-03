# mlops-modelo-fraude

Repositório do **Time de Modelagem** para o modelo de **fraude na solicitação de crédito**: base, treino, avaliação
e a **ficha do modelo**. Ele entrega uma **versão registrada no MLflow**. Não decide nada sobre produção: isso é da
plataforma (repositório `mlops-plataforma-cdc`).

> Projeto didático. Base e modelo **fictícios**.

## Um padrão, vários modelos

Este repositório tem **a mesma estrutura** do `mlops-modelo-cdc` (inadimplência). Muda o problema de negócio; o
jeito de fazer é o mesmo, e é isso que permite a plataforma tratar todos os modelos do mesmo modo.

| | `mlops-modelo-cdc` | `mlops-modelo-fraude` (este) |
|---|---|---|
| Pergunta | O cliente vai pagar? | A solicitação é fraude? |
| Evento | Inadimplência (~7%) | Fraude confirmada (~2%) |
| Nome no MLflow | `modelo_score_cdc_energia` | `modelo_fraude_solicitacao` |
| Dono do negócio | Políticas de Crédito | Prevenção a Fraudes |
| Sinais mais fortes | Atrasos, parcela sobre a renda, score | Troca recente de telefone, dispositivo novo, tentativas em 24 h, madrugada |
| Estrutura, testes, CI, ficha, notebook | **iguais** | **iguais** |

## Mapa

```
ficha_modelo.yaml      certidão do modelo (variáveis, períodos, evento, direção esperada, dono do negócio)
src/gerar_base.py      fabrica a base sintética (no lugar da consulta ao data lake)
src/treino.py          lê a ficha, treina, avalia fora do tempo e registra no MLflow
variantes.yaml         experimentos: cada variante (algoritmo, variáveis) vira uma versão para comparar
tests/test_treino.py   testes rápidos, sem MLflow
notebooks/             caderno de laboratório: exploração, avaliação e comparação de alternativas
docs/                  uma página por etapa: o que é, por que assim, como testar, em produção
.github/               CI (GitHub Actions) e modelo de PR
azure-pipelines.yml    o mesmo CI, pronto para quando o repositório for para o Azure DevOps
```

## Passo a passo

Leia primeiro `docs/etapa-01-base-e-treino.md`. Depois:

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                          # 7 testes rápidos, sem MLflow
python src\gerar_base.py           # cria data\base_fraude.csv
python src\treino.py --sem-mlflow  # só olha as métricas
python src\treino.py               # registra no MLflow como modelo_fraude_solicitacao
```
O servidor MLflow precisa estar de pé (veja a etapa 0 no repositório da plataforma).

## Notebook x script

| | `notebooks/01_exploracao_e_treino.ipynb` | `src/treino.py` |
|---|---|---|
| Para quê | Entender a base, avaliar o modelo e comparar alternativas | Treinar e **registrar** a versão oficial |
| Registra no MLflow? | **Não** | Sim |
| Passa pelo CI? | Não | Sim (os testes de `tests/`) |

O notebook usa **as mesmas funções** do `src/`. Quando ele mostra que uma mudança vale a pena, ela vai para o `src/`
por PR, e o registro sai do `treino.py`.

## Métricas da primeira versão (teste fora do tempo, dados sintéticos)

AUC 0,748 · KS 0,400 · taxa de fraude prevista 2,03% × observada 2,09% · AUC treino − teste 0,014.
Os mínimos do Gate para este modelo ainda são uma **proposta** (AUC ≥ 0,70, KS ≥ 0,30, diferença ≤ 1 p.p.) e
precisam ser combinados com Prevenção a Fraudes.

## Variantes: várias versões para comparar

Cada linha de `variantes.yaml` é uma **hipótese** do time (outro algoritmo, menos variáveis, outro ajuste). Cada
variante treinada vira **uma nova versão** de `modelo_fraude_solicitacao` no MLflow, com o nome da variante nas
tags e nos parâmetros. A comparação fica na plataforma (aba Modelos, com o modelo de fraude selecionado).

```powershell
python src\treino.py --todas-variantes --sem-mlflow   # compara no terminal, sem registrar
python src\treino.py --todas-variantes                # registra todas as variantes (menos a base)
python src\treino.py --variante gradient_boosting     # só uma
```

| Variante | A pergunta que ela responde | AUC fora do tempo | Treino − fora do tempo |
|---|---|---|---|
| `base` (v1) | ponto de partida | 0,748 | 0,014 |
| `logit_regularizado` | regularizar mais deixa o modelo mais estável sem perder? | 0,750 | 0,012 |
| `sem_troca_telefone` | quanto perdemos se o fornecedor do dado de telefone sair? | 0,730 | 0,006 |
| `so_sinais_do_pedido` | dá para ter um modelo só com sinais do aparelho, sem bureau? | 0,705 | 0,037 |
| `gradient_boosting` | árvores pegam interações que a regressão não pega? | 0,760 | **0,097** |
| `enxuto` | dá para tirar idade, renda e valor sem perder? (menos dados pessoais) | 0,750 | 0,011 |

Registrar **não** é promover: o Gate da plataforma julga cada versão. A ficha anexada a cada versão já sai com
as variáveis daquela variante, e nenhuma variante pode tirar `tentativas_24h`, que a política usa numa regra.

