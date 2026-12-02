# Etapa 5: API de decisão + log de decisões

## O que é
Um serviço web (FastAPI) que recebe os dados de um cliente, calcula o `p_mau` com o modelo `champion`, aplica a política e devolve **decisão + limite**. Cada decisão é gravada num banco (SQLite) com o cliente anonimizado e as versões do modelo e da política. É a terceira trilha de auditoria.

## Arquivos e para que servem
| Arquivo | Papel |
|---|---|
| `src/api.py` | A API. `criar_app` monta o serviço; `criar_app_padrao` carrega política e champion do MLflow. Endpoints: `POST /decidir`, `GET /saude`. |
| `src/registro_decisoes.py` | Banco de decisões: `iniciar_banco`, `gravar_decisao`, `ler_decisoes`, `hash_cliente` (HMAC). |
| `tests/test_api.py` | 8 testes com modelo falso (rodam no CI, sem MLflow). Inclui o **teste de paridade** online × lote. |
| `scripts/iniciar_api.ps1` | Sobe a API na porta 8000 (janela aberta). |
| `scripts/enviar_pedidos.py` | Simula a originação enviando N clientes da base de teste (`--deriva` piora a carteira). Enche o log para o monitoramento. |

## Por que assim (e alternativas)
- **Versão do modelo fixada na partida:** a API converte o alias `champion` em número de versão ao subir. Mover o alias no MLflow não muda o modelo em uso; a troca em produção exige reiniciar (decisão consciente). Alternativa: consultar o alias a cada pedido (troca "silenciosa", difícil de auditar e de reverter).
- **Esquema do pedido vem da assinatura do modelo:** não há lista de variáveis à mão na API. Alternativa: classe fixa, que fica defasada quando o modelo muda.
- **Falha na partida** se a política exige campo que o modelo não recebe.
- **Mesma política online e em lote** (`aplicar_politica`), provado por teste de paridade.
- **HMAC do cliente (LGPD):** o banco não guarda o identificador; com a chave, o time consegue localizar as decisões de um cliente. Alternativa: guardar o id puro (risco de vazamento) ou hash simples sem chave (reversível por tentativa).
- **SQLite:** simples para aprender. Produção: banco gerenciado.

## O que acontece se faltar
Sem log de decisões não há auditoria nem monitoramento; sem versão registrada na decisão não se sabe qual modelo negou o cliente; sem validação de entrada, texto ou campo ausente chega ao modelo.

## Como rodar
Janela 1 (MLflow) já de pé. Janela 2 (plataforma, env ativo):
```powershell
$env:SEGREDO_HASH = "um-segredo-seu"
.\scripts\iniciar_api.ps1          # deve imprimir: API pronta: modelo_score_cdc_energia v2 ...
```
Abra http://127.0.0.1:8000/docs, clique em `POST /decidir` → Try it out, preencha e execute. Ou, em outra janela:
```powershell
python scripts/enviar_pedidos.py 200
```
Teste também: um pedido sem um campo (deve dar 422), e `GET /saude` (mostra versões ativas).

## Em produção
API em contêiner/endpoint gerenciado (ex.: SageMaker Endpoint ou ECS), autenticação, segredo no Secrets Manager, log em banco gerenciado, troca de modelo por deploy controlado.

## Perguntas de defesa
1. *Por que mover o `champion` não troca o modelo da API na hora?* A versão é fixada na partida; a troca é feita reiniciando, de forma consciente e auditável.
2. *Como sei qual modelo decidiu o cliente X?* O log guarda versão do modelo e da política em cada linha.
3. *Por que não guardar o CPF?* LGPD; guardamos o HMAC, que só quem tem a chave consegue recalcular.
4. *Como garanto que o que simulamos é o que a API faz?* Mesma função de política e teste de paridade.
5. *O que acontece se o modelo novo tiver variável nova?* O esquema vem da assinatura; a API se adapta, e o gate já conferiu o contrato com a ficha. A política só falha na partida se exigir um campo ausente.
