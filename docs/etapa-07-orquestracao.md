# Etapa 7: Orquestração (Dagster)

## O que é
Até a etapa 6, alguém precisa lembrar de rodar o monitor. O **orquestrador** dispara rotinas no horário, registra cada execução (sucesso, falha, duração) e permite reexecutar. Ele não calcula nada: só chama o que já existe.

## Arquivos e para que servem
| Arquivo | Papel |
|---|---|
| `orquestracao/definicoes.py` | Define o **op** (roda `scripts/monitorar.py`), o **job** `monitorar_cdc_energia` e o **schedule** (de hora em hora, 8h às 18h, seg a sex, fuso de São Paulo). |
| `requirements-orquestracao.txt` | Dagster separado do `requirements.txt` principal: o CI e a API não precisam instalá-lo. |

## Por que assim (e alternativas)
- **O op só chama o script por subprocesso:** o script continua utilizável à mão e a lógica de monitoramento não fica presa ao Dagster. Alternativa: importar as funções dentro do op (mais acoplado).
- **Schedule nasce desligado:** ligar uma rotina automática é uma decisão consciente, feita na tela.
- **Falha com o final da saída na mensagem:** quem abre a execução vermelha já vê o motivo.
- **Por que um orquestrador e não o Agendador de Tarefas do Windows ou cron?** Histórico, tela de falhas, reexecução e dependência entre passos. Para uma única tarefa, cron resolveria; o Dagster vale quando há várias (monitorar, gerar referência, relatórios).

## O que acontece se faltar
O monitoramento só roda quando alguém lembra; um problema de carteira pode ficar dias sem ser visto.

## Como rodar
```powershell
pip install -r requirements-orquestracao.txt
dagster dev -m orquestracao.definicoes          # abre http://127.0.0.1:3000
```
Na tela: **Jobs → monitorar_cdc_energia → Launchpad → Launch Run**. A execução fica verde e mostra a linha `Status: ...` no log. Em **Automation** você vê o schedule (desligado); ligue-o só para demonstrar.
Pré-requisito: `decisoes.db` com decisões e a referência da versão (etapas 5 e 6).

## Em produção
MWAA (Airflow) ou Step Functions para o job; EventBridge para o horário; alerta (e-mail/Slack) quando o status for `acao`.

## Perguntas de defesa
1. *Para que serve o Dagster se o script já funciona?* Agenda, registra e mostra falhas; tira a dependência de memória humana.
2. *Por que o schedule nasce desligado?* Para ninguém ligar uma rotina em produção sem querer.
3. *O Dagster calcula o PSI?* Não, só chama o `monitorar.py`.
4. *E se o monitor falhar?* O run fica vermelho com a causa na mensagem e pode ser reexecutado.
