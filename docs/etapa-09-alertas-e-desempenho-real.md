# Etapa 9: Alertas automáticos e desempenho real (fase B)

## O que é
Duas peças que fecham o monitoramento:
1. **Alerta:** quando o status do monitor vira `acao`, alguém é avisado (registro em `alertas.log` e, opcionalmente, mensagem no Slack/Teams).
2. **Fase B, desempenho real:** cruza as decisões com o **desfecho** (quem inadimpliu) e mede o **AUC e o KS reais**. Responde "o champion está pior do que deveria?", o que PSI/CSI não conseguem responder.

## Arquivos e para que servem
| Arquivo | Papel |
|---|---|
| `src/alertas.py` | `emitir_alerta` grava em `alertas.log` e, se existir `ALERTA_WEBHOOK_URL`, envia um POST `{"text": ...}`. `deve_alertar` lê do YAML quais status alertam. |
| `src/desempenho_real.py` | `avaliar`: casa decisões e desfechos pelo hash do cliente, calcula AUC e KS reais e classifica pela queda em relação ao AUC esperado. |
| `scripts/avaliar_desempenho_real.py` | Roda a avaliação, grava o resultado no MLflow (experimento `monitoramento_cdc_energia`) e alerta se preciso. |
| `scripts/monitorar.py` (atualizado) | Passa a emitir alerta quando o status entra em `alertas.niveis_que_alertam`. |
| `scripts/enviar_pedidos.py` (atualizado) | `--desfechos` grava `desfechos.csv` (simula o desfecho chegando depois); `--embaralhar` quebra a relação score-desfecho. |
| `config/monitoramento_cdc_energia.yaml` (atualizado) | Seções `alertas` e `desempenho_real` (mínimo de desfechos e limites de queda). |
| `tests/test_alertas_e_desempenho.py` | 7 testes: modelo bom fica ok, modelo sem poder dispara ação, poucos desfechos não opinam, alerta grava no log. |

## Como o "esperado" é definido
O AUC esperado de uma versão é o **`auc_oot`** que ela teve no treino (fora do tempo), lido do run no MLflow. O AUC real é medido nas decisões que a API tomou. A **queda** = esperado menos real. Limites no YAML: atenção a partir de 0,05 e ação a partir de 0,10.

## Por que assim (e alternativas)
- **Mínimo de 500 desfechos:** com ~40 maus o AUC oscila cerca de ±0,05 só por acaso. Com limites menores, o monitor daria falso alarme. Na minha primeira tentativa com 600 clientes, uma queda de 0,085 por pouco disparou ação: por isso subi o mínimo e os limites e demonstro com 1.500.
- **Alerta em arquivo + webhook:** o arquivo é sempre auditável; o webhook é opcional e, se falhar, não derruba o monitor.
- **Resultado gravado no MLflow:** fica o histórico de desempenho real por versão, ao lado das métricas de treino.
- **Desfechos simulados:** na vida real chegam meses depois, de outro sistema (cobrança), com a mesma chave (hash do cliente). Alternativa na AWS: SageMaker Model Monitor (qualidade do modelo) + CloudWatch/SNS.

## O que acontece se faltar
Sem a fase B, só se sabe que a carteira mudou, nunca se o modelo piorou. Sem alerta, o status ruim fica só na tela.

## Como rodar
Com MLflow e API de pé (na pasta da plataforma, e o `SEGREDO_HASH` igual na API e no script):
```powershell
python scripts/enviar_pedidos.py 1500 --desfechos
python scripts/avaliar_desempenho_real.py           # esperado: Status: ok (AUC real perto do esperado)
```
Para ver o alerta, reinicie a API com `decisoes.db` e `desfechos.csv` apagados e rode:
```powershell
python scripts/enviar_pedidos.py 1500 --desfechos --embaralhar
python scripts/avaliar_desempenho_real.py           # AUC real cai muito: Status: acao + ALERTA
type alertas.log
```
Apague `decisoes.db` e `desfechos.csv` **antes** de subir a API (se apagar com ela de pé, ela dá erro 500).
Resultado do meu teste: normal AUC real 0,697 (esperado 0,719, ok); embaralhado AUC real 0,558 (queda 0,161, ação).
Para testar o webhook: `$env:ALERTA_WEBHOOK_URL = "<url do Slack ou Teams>"` antes de rodar.

## Em produção
Desfechos vindos do sistema de cobrança em uma tabela; job agendado (Dagster) rodando a avaliação, por exemplo, mensalmente; alerta em canal do time ou e-mail; decisão de retreino acionada pelo alerta.

## Perguntas de defesa
1. *Como sei que o champion está pior?* Pelo AUC real, medido com o desfecho, comparado ao AUC esperado do treino. O PSI só diz que a carteira mudou.
2. *Por que não alertar com poucos desfechos?* O AUC oscila por acaso; alertaria em falso.
3. *Por que o desfecho é simulado aqui?* Na realidade chega meses depois; aqui simulamos a chegada para provar o mecanismo.
4. *Quem recebe o alerta?* Quem estiver no canal configurado no webhook; em produção, o time dono do modelo e a plataforma.
5. *E depois do alerta?* Investigar causa, falar com Políticas, e se persistir pedir retreino ou fazer rollback (etapa 8).
