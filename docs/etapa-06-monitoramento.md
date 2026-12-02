# Etapa 6: Monitoramento (fase A: estabilidade da carteira)

## O que é
Depois de entrar em produção, a pergunta deixa de ser "o modelo é bom?" (gate) e passa a ser "**o cliente de hoje parece com o cliente em que o modelo foi treinado?**". O monitor compara a carteira atual (decisões gravadas pela API) com uma **referência** e devolve um status: `ok`, `atencao` ou `acao`.

## Arquivos e para que servem
| Arquivo | Papel |
|---|---|
| `config/monitoramento_cdc_energia.yaml` | Limites de alerta (PSI 0,10 / 0,25; variação de negócio 10% / 20%) e mínimo de decisões (100). Dono: Plataforma + Políticas. |
| `src/monitoramento.py` | Contas: `psi`, classificação, `indicadores`, `comparar` (CSI por variável, PSI do score, negócio). |
| `scripts/gerar_referencia.py` | Monta a referência da versão: safras de **treino** (da ficha) pontuadas pelo modelo e pela política → `referencia/referencia_v<versao>.csv`. |
| `scripts/monitorar.py` | Lê `decisoes.db`, compara com a referência da versão que decidiu, imprime resumo e gera `relatorio_monitoramento_<rotulo>.html`. |
| `tests/test_monitoramento.py` | 8 testes: PSI zero para amostras iguais, cresce com o deslocamento, limites inclusivos, poucas decisões não alertam, deriva dispara ação. |

## O que cada medida diz
- **PSI do score:** a distribuição dos scores mudou? Sinal de que a carteira mudou.
- **CSI por variável:** a mesma conta para cada entrada. Diz **onde** mudou (ex.: `atrasos_fatura_12m`).
- **Taxa de aprovação / limite médio / p_mau médio dos aprovados:** o efeito prático na política (a perda esperada da carteira aprovada).
- Regra de bolso do PSI: abaixo de 0,10 estável; 0,10 a 0,25 atenção; acima de 0,25 ação.

## Por que assim (e alternativas)
- **Referência = carteira de treino pontuada pela versão:** é o "normal" do modelo. Alternativa: usar a carteira de teste (também válido, mas o treino é o convencional para estabilidade).
- **Mínimo de decisões:** com poucos clientes o PSI oscila por acaso; sem esse mínimo, o monitor gritaria em falso.
- **Limites no YAML, não no código:** o apetite de alerta é decisão de risco e muda sem mexer em Python.
- **Uma referência por versão:** modelo novo, referência nova.

## Limitação (diga com clareza ao Gustavo)
Esta é a **fase A**: só vê entradas e scores. O desempenho real (AUC/KS reais) exige o **desfecho** (quem inadimplou), que só chega meses depois. Isso é a **fase B**, não implementada aqui; em produção seria uma tabela de desfechos cruzada com as decisões pelo hash do cliente.

## Como rodar
Com MLflow e API de pé, na pasta `mlops-plataforma-cdc`:
```powershell
python scripts/gerar_referencia.py                 # referência do champion (uma vez por versão)
python scripts/enviar_pedidos.py 300               # tráfego normal
python scripts/monitorar.py                        # esperado: Status: ok
python scripts/enviar_pedidos.py 300 --deriva      # carteira piorando
python scripts/monitorar.py --ultimas 300          # esperado: acao (aprovação cai ~30%; CSI de atrasos_fatura_12m em ação)
```
Abra o `relatorio_monitoramento_*.html` no navegador. Resultado que obtive no teste: normal PSI 0,026 (ok); com deriva, PSI 0,223 (atenção) e `atrasos_fatura_12m` CSI 0,29 (ação).

## Em produção
Janela por data (ex.: últimos 7 dias), execução agendada (etapa 7), alerta por e-mail/Slack, e a fase B com os desfechos. Na AWS: SageMaker Model Monitor.

## Perguntas de defesa
1. *O que é PSI e por que 0,10 e 0,25?* Mede mudança de distribuição; limites são a convenção de mercado, aqui configuráveis.
2. *PSI alto significa que o modelo piorou?* Não necessariamente: significa que a carteira mudou. Só o desfecho (fase B) diz se o modelo erra mais.
3. *Qual a diferença entre PSI e CSI?* PSI olha o score; CSI olha cada variável e aponta onde mudou.
4. *O que fazer com um alerta de ação?* Investigar a causa (campanha, canal, mudança de dados), acionar Políticas e, se persistir, pedir retreino ao time de modelagem.
5. *Por que não alertar com poucas decisões?* Evita falso alarme por ruído de amostra.
