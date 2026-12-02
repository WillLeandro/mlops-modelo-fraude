# Etapa 2: Política de crédito (modelo ≠ política)

## O que é
O modelo só estima **p_mau** (chance de inadimplência). A **política** transforma isso em decisão (aprovar / análise / negar) e em **limite**. As regras ficam em um YAML mantido por **Políticas**; o código só as lê e aplica.

## Arquivos e para que servem
| Arquivo | Papel |
|---|---|
| `config/politica_cdc_energia.yaml` | As regras: cortes de p_mau, regras eliminatórias, faixas de limite, teto. Tem `versao`. Dono: Políticas. |
| `src/politica.py` | Motor: `carregar_politica` (lê e valida), `aplicar_politica` (decide em lote), `campos_exigidos` (o que a política precisa de entrada). |
| `tests/test_politica.py` | 9 testes, cada um é uma regra de negócio escrita como frase. Rodam no CI. |
| `scripts/simular_politica.py` | Carrega uma versão do modelo, aplica a política na base de teste e mostra % de aprovação e limite médio. Aceita `--aprovar-ate` para simular um corte sem editar o YAML. |

## Por que assim (e alternativas)
- **Política em YAML, fora do código:** Políticas muda regra sem saber Python; cada mudança vira pull request com histórico e rollback por `git revert`. Alternativa: regras dentro do código do modelo (cada mudança de corte viraria retreino/redeploy do modelo e misturaria responsabilidades) ou tabela em banco (perde revisão por PR).
- **Mesma função para online e lote:** o que Políticas simula é o que a API faz. Alternativa: duas implementações, que inevitavelmente divergem.
- **Validação na leitura:** erro de digitação no YAML (corte invertido, operador inexistente) quebra na hora, não na decisão do cliente.
- **Limite = mínimo de (pedido, múltiplo × renda, teto):** nunca libera mais do que o cliente pediu nem o que o produto permite.

## O que acontece se faltar
Sem separação, trocar um corte exige mexer no modelo; sem testes, uma edição no YAML pode inverter uma regra sem ninguém perceber; sem validação, o erro aparece com cliente real.

## Como rodar
```powershell
pytest -q                                   # 9 testes da política
python scripts/simular_politica.py 1        # versão 1 do modelo (servidor MLflow de pé)
python scripts/simular_politica.py 1 --aprovar-ate 0.07
```
Resultado esperado com a v1: ~58% aprovados, ~25% análise, ~13% negados por score, ~4% por regra; com corte 0,07 a aprovação sobe para ~65%.

## Em produção
A política viveria no repositório da plataforma com dono Políticas (CODEOWNERS exigindo o aceite deles no PR). O simulador rodaria sobre a carteira real recente antes de cada proposta de mudança.

## Perguntas de defesa
1. *Por que o corte não está no modelo?* Porque corte é decisão de negócio/risco, muda com apetite e conjuntura; modelo muda com dados. Ciclos e donos diferentes.
2. *Quem pode mudar um corte e como se audita?* Políticas, via PR; histórico no Git; versão no YAML; cada decisão grava a versão da política (etapa 5).
3. *Uma regra eliminatória pode vencer um score ótimo?* Sim, de propósito: riscos que a política não aceita, independentes do modelo (teste `test_regra_eliminatoria_vence_score_bom`).
4. *Como sei o impacto de mudar o corte?* Simulando com `simular_politica.py` na base antes de propor.
5. *Por que o corte é inclusivo (<=)?* Convenção explícita e testada, para não haver ambiguidade em p_mau exatamente igual ao corte.
