# Etapa 3: Gate de promoção e aprovação humana

## O que é
O **gate** é a catraca entre "versão registrada" e "versão em produção". Ele examina uma versão **já registrada** no MLflow com uma bateria de testes. Passando, uma **pessoa nomeada** assina e só então o alias `champion` é movido. Registrar ≠ promover.

## Arquivos e para que servem
| Arquivo | Papel |
|---|---|
| `config/gate_cdc_energia.yaml` | Pisos numéricos (AUC, KS, calibração, tolerância vs champion). Dono: Plataforma + Políticas, **não** o time de modelagem. |
| `gate/test_gate_modelo.py` | Os testes do gate. Lê a **ficha da própria versão** (artefato do run) para o contrato de variáveis e o sentido de negócio. |
| `scripts/promover.py` | Roda o gate; reprovado grava tag e sai com erro; aprovado exige nome do aprovador, grava tags de auditoria e move `champion`. |
| `scripts/demo_modelo_ruim.py` | Registra um modelo com alvo embaralhado para provar que o gate barra. |

## Os 8 grupos de verificação
1. **Contrato:** colunas da assinatura = colunas da ficha. 2. **Formato** da saída (n×2). 3. **Sanidade:** probabilidades em [0,1]. 4. **Desempenho:** AUC e KS acima do piso, fora do tempo. 5. **Calibração:** taxa de mau prevista ≈ observada. 6. **Não pior que o champion** (pulado na primeira promoção). 7. **Sentido de negócio:** piora cada variável e confere se o risco se move como a ficha diz. 8. **Política compatível:** os campos que a política exige chegam ao modelo.

## Por que assim (e alternativas)
- **Régua fora do time de modelagem:** quem desenvolve não define sozinho o critério de aprovação (separação de funções). Alternativa: pisos dentro do repo do modelo, mais simples mas o autor "se auto-aprova".
- **Ficha lida da versão, não de arquivo fixo:** cada versão é julgada pelo que ela própria declarou; evita avaliar o modelo novo com a lista de variáveis do antigo.
- **Aprovação humana nomeada + tags no MLflow:** responde "quem liberou, quando, o que substituiu, com qual versão do gate". Alternativa: promoção 100% automática (mais rápida, sem responsabilização).
- **Gate separado de `tests/`:** o CI do código não depende de haver candidato.
- **Pisos fixos + comparação com champion:** os pisos impedem o "pouco pior que o anterior, várias vezes" de degradar o modelo ao longo do tempo; a comparação impede regressão.

## O que acontece se faltar
Sem gate, qualquer versão registrada poderia virar produção; sem teste de sentido de negócio, um modelo com coeficiente invertido passa pelo AUC; sem aprovador nomeado, não há responsável.

## Como rodar
```powershell
python scripts/promover.py 1 "Seu Nome"          # gate + promoção (1ª vez: vira champion)
python scripts/demo_modelo_ruim.py               # cria a versão 2 ruim (imprime o número)
python scripts/promover.py 2 "Seu Nome"          # deve REPROVAR (AUC, KS, sentido de negócio)
```
Na interface do MLflow, aba Models: a versão 1 mostra o alias `champion` e as tags `aprovado_por`, `gate_testes`, etc.; a 2 mostra `gate_testes=reprovado`.

## Em produção
Mesmo desenho, com o gate no CI/CD e a assinatura como aprovação de ambiente (GitHub Environments com revisor obrigatório) ou etapa de aprovação manual no pipeline. Na AWS: SageMaker Model Registry com status `Approved`.

## Perguntas de defesa
1. *Por que o modelo que acabei de treinar não vira produção sozinho?* Registro só cria versão; produção segue o alias, movido apenas pelo gate + assinatura.
2. *Quem define os pisos?* Plataforma e Políticas, para não haver autoaprovação.
3. *O que o teste de sentido de negócio pega que o AUC não pega?* Modelos que acertam por correlação espúria mas reagem de forma absurda a mudanças na carteira.
4. *E se o time mandar um modelo ruim?* Gate reprova, grava tag e o champion atual segue (demonstrado com a versão 2).
5. *Como faço rollback de modelo?* Movendo o alias `champion` para a versão anterior (etapa 8) e reiniciando a API.
