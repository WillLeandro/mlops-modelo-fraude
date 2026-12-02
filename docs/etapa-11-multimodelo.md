# Etapa 11: plataforma multimodelo (um código, vários problemas de negócio)

## O que esta etapa resolve

Até a etapa 10, a plataforma tinha o CDC Energia escrito no código: o `promover.py` lia o nome do modelo na política
do CDC, o Gate lia a base do CDC, a API subia sempre o CDC. Um segundo modelo (fraude na solicitação) obrigaria a
**copiar** todos os scripts.

Aqui a plataforma passa a ter um **catálogo de modelos** (`config/modelos.yaml`). O código é um só; o que muda por
modelo fica em arquivos de configuração.

Na química: é como um equipamento de laboratório com **um método por análise**. O cromatógrafo é o mesmo; o que
muda é o método (coluna, temperatura, padrão de calibração). Ninguém compra um cromatógrafo novo para cada análise.

## O que é igual e o que muda por modelo

| Igual para todos (código) | Muda por modelo (configuração) |
| --- | --- |
| Gate (`gate/test_gate_modelo.py`) | Régua do Gate: `config/gate_<modelo>.yaml` |
| `promover.py`, `reverter_champion.py` | Nome no MLflow e alias: na política do modelo |
| API (`src/api.py`) | Política (cortes, regras, nomes das decisões): `config/politica_<modelo>.yaml` |
| Motor de política (`src/politica.py`) | Porta da API: `api_url` no catálogo |
| Monitoramento (`src/monitoramento.py`, `monitorar.py`) | Limites de PSI/negócio e alertas: `config/monitoramento_<modelo>.yaml` |
| Log de decisões (um banco, coluna `modelo`) | Referência: `referencia/<modelo>/referencia_v<N>.csv` |
| Tela (`app_demo.py`) | Formulário da Simulação e textos (risco, evento, "aprovados"/"que seguiram") |

O **alvo** (inadimplente, fraude) e as **variáveis** continuam vindo da **ficha** de cada versão, como antes.

## Os dois modelos de hoje

| | CDC Energia | Fraude na solicitação |
| --- | --- | --- |
| Pergunta | Este cliente vai pagar? | Este pedido é de verdade? |
| Dono do negócio | Crédito / Políticas | Prevenção a Fraudes |
| Decisões | aprovado / analise / negado_score / negado_regra | seguir / revisar / bloquear / bloquear_regra |
| Libera limite? | Sim (e calcula a parcela) | Não: quem segue vai para a análise de crédito |
| API | porta 8000 | porta 8001 |
| Gate (proposta) | AUC ≥ 0,68, KS ≥ 0,28, calibração ≤ 2 p.p. | AUC ≥ 0,70, KS ≥ 0,30, calibração ≤ 1 p.p. |
| Alerta a partir de | ação | atenção (ataque de fraude começa pequeno) |

## Decisões de desenho

- **Uma API por modelo, mesmo código.** A variável `MODELO` diz qual modelo a API sobe. Se a API de fraude cair, a do
  CDC continua respondendo. Na AWS, isso vira um endpoint do SageMaker por modelo.
- **Um log só, com a coluna `modelo`.** Auditoria num lugar só; o monitoramento filtra pelo modelo. Linhas antigas
  (sem a coluna) contam como CDC, que era o único modelo. O banco não é reescrito.
- **Rótulos na política, não no código.** O motor trabalha com quatro "posições" fixas (aprovado, análise, negado
  pelo score, negado por regra). Cada política dá o nome que faz sentido para o negócio dela.
- **Política sem limite é válida.** Fraude não decide quanto liberar; `limite_liberado` fica 0 no log e `null` na
  resposta da API.
- **Sem `--modelo`, vale o padrão (CDC).** Todo comando antigo continua funcionando igual.
- **`p_mau` virou "probabilidade do evento ruim".** O nome da coluna ficou o mesmo para não quebrar o log, a
  referência e os gráficos. No CDC é inadimplência; na fraude é fraude. A tela mostra o nome certo de cada um.

## Comparar várias versões do mesmo modelo

O repositório da fraude tem `variantes.yaml`: cada variante (outro algoritmo, menos variáveis, outro ajuste) vira
uma versão nova no MLflow (`python src/treino.py --todas-variantes`). Na aba Modelos, com a fraude selecionada:

1. a tabela **lado a lado** mostra, por versão: a variante, o resultado do Gate e em qual teste reprovou, e as
   métricas (AUC, sobreajuste, KS, calibração);
2. o botão **"Avaliar no Gate"** roda o Gate em várias versões **sem promover** (`avaliar_candidata.py`). A coluna
   Gate se preenche e o relatório de cada uma fica anexado no MLflow;
3. o gráfico **treino x fora do tempo** mostra quem "decorou" o treino.

O Gate da fraude ganhou um teste a mais, configurado só no YAML dela: `diferenca_max_auc_treino_oot: 0.05`
(AUC no treino menos AUC fora do tempo). O CDC não tem essa linha, então para ele o teste é pulado. É o exemplo
de "mesmo código, régua por modelo": a regra nova vale para quem a declarar.

Resultado com as variantes de hoje (dados sintéticos):

| Versão | Variante | Gate | Por quê |
| --- | --- | --- | --- |
| v1 | base | champion | |
| v2 | logit_regularizado | passou | AUC 0,750, igual ou melhor que o champion |
| v3 | sem_troca_telefone | reprovou | AUC 0,730: mais de 0,01 abaixo do champion |
| v4 | so_sinais_do_pedido | reprovou | AUC 0,705: mais de 0,01 abaixo do champion |
| v5 | gradient_boosting | reprovou | maior AUC (0,760), mas 0,857 no treino: sobreajuste de 0,097 |

Os números das versões dependem da ordem em que foram registradas no seu MLflow.

## Como testar

```powershell
pytest -q                                  # inclui tests/test_multimodelo.py (catálogo, fraude, log antigo)

# com MLflow e as duas APIs no ar
python scripts\enviar_pedidos.py 300 --modelo fraude_solicitacao
python scripts\enviar_pedidos.py 300 --modelo fraude_solicitacao --deriva     # "ataque de fraude"
python scripts\monitorar.py --modelo fraude_solicitacao --ultimas 300         # deve dar ação
python scripts\monitorar.py                                                   # CDC: não é afetado
```

## O que ainda é só do CDC

- `rotina_retreino.py` e os jobs do Dagster (`orquestracao/`). Já leem só as decisões do CDC; o retreino da fraude
  está desligado no YAML dela (`retreino.ativo: false`).
- `demo_modelo_ruim.py` (demonstração da etapa 3).
