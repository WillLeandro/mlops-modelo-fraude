# Etapa 10: retreino automático (a candidata é automática, a promoção é humana)

## O que esta etapa resolve

Até a etapa 9, o monitoramento **detecta** que o modelo piorou e **avisa**, mas alguém precisa lembrar de retreinar.
Aqui o treino de uma versão nova passa a ser disparado por regra. **A promoção continua exigindo uma pessoa.**

## O que é automático e o que não é

| Passo | Automático? |
| --- | --- |
| Medir o desempenho real do champion | Sim |
| Decidir "é hora de retreinar?" (regra do YAML) | Sim |
| Treinar e registrar a versão como **candidata** | Sim |
| Rodar o gate na candidata (sem promover) | Sim |
| Comparar candidata x champion e simular a política | Sim (gera relatório) |
| Avisar o time | Sim |
| **Ler o relatório e decidir** | **Pessoa (Políticas)** |
| **Promover a champion** (`promover.py` com aprovador nomeado) | **Pessoa** |
| Reiniciar a API | Pessoa/Plataforma |

## Fluxo

```
Dagster (agenda diária) -> rotina_retreino.py
   1. mede o desempenho real do champion (fase B)
   2. levanta fatos: idade do champion, último retreino automático, candidata pendente
   3. src/retreino.py decide (regras do YAML)
        |-- não: imprime o motivo ("Retreino: nao (...)") e termina
        '-- sim: treina (código da Modelagem) -> nasce versão candidata, com tags de origem
                 -> avaliar_candidata.py: gate + comparação + simulação -> relatorios/candidata_vN.md
                 -> aviso em alertas.log (e webhook, se configurado)
                 -> FIM. Uma pessoa lê o relatório e roda promover.py se concordar.
```

## Arquivos

| Arquivo | O que faz | Quem mantém |
| --- | --- | --- |
| `config/monitoramento_<produto>.yaml` (seção `retreino`) | Gatilhos, intervalo mínimo, uma candidata por vez | Políticas e Plataforma, por PR |
| `src/retreino.py` | Função pura que decide retreinar ou não, com o motivo | Plataforma |
| `src/desempenho_real.py` | Catálogo de métricas (auc, ks, brier) e comparação com o esperado | Plataforma |
| `src/gate_runner.py` | Roda o gate (usado por `promover.py` e `avaliar_candidata.py`) | Plataforma |
| `scripts/rotina_retreino.py` | Orquestra a rotina inteira | Plataforma |
| `scripts/avaliar_candidata.py` | Gate em modo avaliação + relatório (não promove) | Plataforma |
| `orquestracao/definicoes.py` | Job `retreinar_cdc_energia` e agenda (nasce **desligada**) | Plataforma |
| `tests/test_retreino.py` | Testa a regra de retreino e as métricas configuráveis | Plataforma |

## Quais métricas disparam? Quem escolhe é o produto

O AUC não serve para todo produto. No YAML, `desempenho_real.metricas` lista as métricas que valem e o limite de
**piora** de cada uma (queda no AUC/KS, aumento no Brier). O catálogo em `src/desempenho_real.py` diz como calcular.
Para uma métrica nova: uma linha no catálogo + o treino gravar o valor esperado no MLflow + listá-la no YAML.
O status geral é o **pior** entre as métricas.

## Regras do retreino (`retreino` no YAML)

| Regra | Efeito |
| --- | --- |
| `ativo: false` | Nunca retreina |
| `uma_candidata_pendente_por_vez` | Se há candidata aprovada no gate esperando decisão, **bloqueia** |
| `intervalo_minimo_dias` | Bloqueia mesmo com alerta de ação |
| `gatilhos.desempenho_real_em` | Status da fase B que dispara (padrão: só `acao`) |
| `gatilhos.idade_maxima_dias` | Rede de segurança: retreina se o champion ficar velho |
| PSI/CSI | **Não** disparam treino: carteira mudou não prova que o modelo errou. Só alertam |

## Tags da candidata (rastro)

`origem=retreino_automatico`, `retreino_motivo`, `retreino_em`, `champion_na_epoca`, `gate_avaliacao=passou|reprovou`.
A tag `gate_testes=aprovado` é **só** do `promover.py`. Assim uma avaliação automática nunca vira destino de rollback.

## Como rodar (MLflow e API de pé; modelo v1 promovido)

```powershell
python scripts/enviar_pedidos.py 800 --desfechos --embaralhar   # simula o modelo perdendo o poder
python scripts/rotina_retreino.py --so-decidir                  # mostra a decisão, sem treinar
python scripts/rotina_retreino.py                               # decide, treina, avalia e avisa
# abra relatorios/candidata_vN.md, leia, e se concordar:
python scripts/promover.py N "Nome do Aprovador"
```

Rodar a rotina de novo logo em seguida mostra `Retreino: nao (já existe candidata aguardando decisão)`.

## Limitações do protótipo

- A base sintética é estática, então a candidata sai idêntica ao champion. O que se valida é o **mecanismo**.
- Em produção o treino recebe uma janela de dados **com desfecho já maduro** e usa uma versão fixa do código da Modelagem.
- A decisão de quem recebe o aviso (Políticas, com cópia à Modelagem) e o canal (e-mail, chat) são de processo.
