# Etapa 8: Mudança de política e rollback

## O que é
O sistema já roda; agora ele precisa **mudar com segurança** e **voltar atrás rápido**. Há dois ciclos, com mecanismos e auditorias diferentes:

| O que muda | Onde vive | Como muda | Como volta | Auditoria |
|---|---|---|---|---|
| **Política** (cortes, regras, limites) | YAML no GitHub | Pull request | `git revert` do PR | Git (autor, revisor, data) + `versao_politica` em cada decisão |
| **Modelo** | MLflow Registry | gate + assinatura (`promover.py`) | `reverter_champion.py` | tags na versão + `versao_modelo` em cada decisão |

## Arquivos
| Arquivo | Papel |
|---|---|
| `scripts/reverter_champion.py` | Rollback de modelo: só aceita versão com `gate_testes=aprovado`, exige nome e motivo, grava `rollback_por/em/de/motivo`. |
| `config/politica_cdc_energia.yaml` | Muda a política (e sobe o campo `versao`). |

## Ciclo 1: mudança de política (passo a passo)
1. **Simular o impacto** antes de propor: `python scripts/simular_politica.py 2 --aprovar-ate 0.07`.
2. **Editar o YAML**: `aprovar_ate: 0.07` e `versao: "1.1.0"` (minor = mudança de corte/regra).
3. **Rodar os testes**: `pytest -q` (o CI faz o mesmo no PR).
4. **Abrir o PR** com o resultado da simulação na descrição; Políticas revisam e aprovam.
5. **Merge e reiniciar a API** (`iniciar_api.ps1`). `GET /saude` passa a mostrar a política `1.1.0`.
6. **Conferir no log:** as novas decisões gravam `versao_politica = 1.1.0`.
**Rollback da política:** `git revert` do commit/PR, merge, reiniciar a API. Em `/saude` volta `1.0.0`.

## Ciclo 2: rollback de modelo (passo a passo)
Cenário: a v3 virou champion e o monitor disparou `acao`.
```powershell
python scripts/reverter_champion.py 2 "Seu Nome" "PSI em acao apos a v3"
.\scripts\iniciar_api.ps1            # reinicia: a API usa a versão restaurada
python scripts/gerar_referencia.py 2 # se a referência dessa versão ainda não existir
```
Confira no MLflow: o alias `champion` voltou; a versão restaurada tem as tags `rollback_*`. Em `/saude`, `versao_modelo` volta para a restaurada.
**Trava:** tente reverter para uma versão reprovada (como a do `demo_modelo_ruim`): o script **recusa**.

## Por que assim (e alternativas)
- **Dois ciclos separados:** política e modelo têm donos, ritmos e riscos diferentes. Misturar travaria as duas.
- **Rollback por alias, não por retreino:** é imediato, e a versão restaurada já passou no gate.
- **Trava de "só versão aprovada":** evita que um rollback apressado coloque em produção algo nunca testado.
- **Reinício da API como passo consciente:** a troca em produção nunca acontece "sozinha".
- **Alternativa de rollback:** redeploy do artefato antigo (mais lento e menos auditável).

## O que acontece se faltar
Sem rollback ensaiado, a resposta a um incidente é improvisada; sem trilha, não se sabe quem mudou o quê.

## Perguntas de defesa
1. *Como volto uma política errada?* `git revert` + reinício; o `versao_politica` no log mostra quais decisões usaram cada versão.
2. *Como volto um modelo ruim?* Movendo o alias para uma versão aprovada, com nome e motivo registrados.
3. *Posso voltar para qualquer versão?* Só para as aprovadas pelo gate.
4. *Quanto tempo leva um rollback?* O tempo de rodar o script e reiniciar a API (preencha com o seu tempo medido no ensaio: `[__ min]`).
5. *Como sei qual regra decidiu um cliente passado?* A linha do log guarda as versões do modelo e da política e a entrada.
